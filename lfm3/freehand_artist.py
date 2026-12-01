"""Template-Free Endless Self-Improving Artist (LFM3-Omni-2B + W1 Analog Circuit + ULX3S Board).

    .venv\\Scripts\\python.exe freehand_artist.py draw --subject "a sitting cat" --rounds 5
    .venv\\Scripts\\python.exe freehand_artist.py draw --subject "a sitting cat" --rounds 5 --resume
    .venv\\Scripts\\python.exe freehand_artist.py real --slug a_sitting_cat --port COM5

ZERO hand-authored shape templates or parametric skeletons!
  1. LFM3-Omni-2B invents raw stroke control points from scratch on a 0-100 canvas.
  2. The W1 analog circuit + online-adaptive hand draws those strokes (exact 1 ms ODE).
  3. LFM3 inspects the drawn canvas (with a 0-100 coordinate grid) using its Vision Encoder,
     runs a blind recognition check, critiques flaws, and outputs raw stroke edits (add/replace/delete).
  4. Pairwise visual A/B judgment decides whether the new circuit-drawn piece beats the current best.
  5. Every round is saved atomically (write .tmp -> fsync -> replace) so an endless run survives
     power loss and can resume indefinitely with --resume.
  6. `real` executes the emergent template-free piece live on the real ULX3S FPGA board via COM5.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CIRCUIT_ROOT = HERE.parent / "hybrid-circuit-model" / "hybrid-circuit-model"
if str(CIRCUIT_ROOT) not in sys.path:
    sys.path.insert(0, str(CIRCUIT_ROOT))

from hil.stroke_hand import (  # noqa: E402
    AdaptiveStepModel,
    StrokeSpec,
    render_ink_artwork,
    run_strokes,
)

FREE_DIR = HERE / "freehand_state"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "artwork"


def save_json_atomic(path: Path, data: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _extract_json(text: str):
    m = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, flags=re.S)
    cand = m.group(1) if m else None
    if cand is None:
        a = text.find("{")
        b = text.rfind("}")
        if a != -1 and b > a:
            cand = text[a:b + 1]
    if not cand:
        return None
    for s in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
        try:
            return json.loads(s)
        except Exception:
            pass
    return None


def sanitize_strokes(raw_list: list) -> list[dict]:
    """Validate and clamp LFM3-generated raw strokes into clean dicts."""
    out = []
    if not isinstance(raw_list, list):
        return out
    for idx, item in enumerate(raw_list[:18]):
        if not isinstance(item, dict):
            continue
        pts_raw = item.get("points") or item.get("points_uv") or []
        pts = []
        for p in pts_raw:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    u = float(np.clip(float(p[0]), 6.0, 94.0))
                    v = float(np.clip(float(p[1]), 6.0, 94.0))
                    pts.append([round(u, 1), round(v, 1)])
                except (TypeError, ValueError):
                    pass
        if len(pts) < 2:
            continue
        # Remove consecutive duplicates
        dedup = [pts[0]]
        for p in pts[1:]:
            if abs(p[0] - dedup[-1][0]) + abs(p[1] - dedup[-1][1]) >= 1.5:
                dedup.append(p)
        if len(dedup) < 2:
            continue
        name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(item.get("name", f"stroke_{idx}")))[:28] or f"stroke_{idx}"
        weight = float(np.clip(float(item.get("weight", 1.0)), 0.4, 1.5))
        closed = bool(item.get("closed", False))
        out.append(dict(name=name, points=dedup, weight=round(weight, 2), closed=closed))
    return out


def dicts_to_specs(stroke_dicts: list[dict]) -> list[StrokeSpec]:
    specs = []
    for d in stroke_dicts:
        pts = d["points"]
        # Estimate rough span to tag delicate detail strokes
        arr = np.asarray(pts, dtype=float)
        span = float(np.hypot(*(arr.max(0) - arr.min(0))))
        cat = "detail" if span < 18.0 else "body"
        specs.append(StrokeSpec(
            name=d["name"],
            points_uv=pts,
            weight=float(d.get("weight", 1.0)),
            closed=bool(d.get("closed", False)),
            opacity=0.93 if cat == "body" else 0.88,
            category=cat,
        ))
    return specs


def lfm3_invent_initial(lm, subject: str) -> tuple[list[dict], str]:
    """Ask LFM3-Omni-2B to invent a minimalist ink drawing from a BLANK canvas (zero templates)."""
    prompt = (
        f"You are an ink-brush artist drawing {subject} from scratch on a blank 0-to-100 canvas.\n"
        "Coordinates: x goes 0 (left) to 100 (right); y goes 0 (top) to 100 (bottom).\n"
        "Design 6 to 10 clean, expressive curved strokes (each with 3 to 6 [x, y] points) that clearly form "
        f"{subject}. Keep strokes well-spaced inside [12..88] with graceful curves.\n"
        "Reply ONLY with valid JSON:\n"
        '{"title": "short poetic title", "strokes": [\n'
        '  {"name": "part_name", "weight": 1.1, "closed": false, "points": [[x1, y1], [x2, y2], [x3, y3]]}\n'
        "]}"
    )
    for attempt in range(3):
        rep = lm.generate([{"role": "user", "content": prompt}], mode="text", max_new_tokens=900)
        parsed = _extract_json(rep.text)
        if isinstance(parsed, dict):
            st = sanitize_strokes(parsed.get("strokes", []))
            if len(st) >= 3:
                return st, str(parsed.get("title", f"Study of {subject}"))[:60]
    raise RuntimeError(f"LFM3 did not emit valid initial strokes after 3 tries. Last reply:\n{rep.text[:400]}")


def lfm3_visual_critique_and_edit(lm, subject: str, img_path: Path, grid_path: Path,
                                  cur_strokes: list[dict], round_idx: int) -> dict:
    """LFM3 looks at its own circuit-drawn freehand piece, runs blind recognition, and edits raw strokes."""
    # 1. Blind recognition check (no hint of subject!)
    blind = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(img_path)},
        {"type": "text", "text": "What object, animal, or scene does this minimalist ink drawing look like? Answer in 2-6 words."},
    ]}], mode="text", max_new_tokens=24).text.strip()

    # 2. Vision-guided critique + raw stroke edits on the 0-100 grid
    compact = json.dumps(cur_strokes)
    prompt = (
        f"You are drawing {subject} from scratch through a real analog circuit (draft #{round_idx}).\n"
        "The image shows your actual circuit-drawn ink strokes overlaid on the 0-to-100 coordinate grid "
        "(x left-to-right, y top-to-bottom).\n"
        f"Your current strokes JSON:\n{compact}\n\n"
        f"Inspect the image carefully. How close is it to a genuinely artful, clearly recognizable {subject}?\n"
        "Propose 1 to 3 concrete raw stroke edits (replace an existing stroke with better [x,y] points, "
        "add a missing stroke, or delete a messy stroke) to visibly improve the drawing.\n"
        "Reply ONLY with valid JSON:\n"
        "{\n"
        '  "score_1_to_10": 6.5,\n'
        '  "critique": "one concise sentence diagnosing the biggest visual flaw",\n'
        '  "replace": [{"name": "existing_name", "weight": 1.0, "closed": false, "points": [[x,y], ...]}],\n'
        '  "add": [{"name": "new_part", "weight": 0.9, "closed": false, "points": [[x,y], ...]}],\n'
        '  "delete": ["bad_stroke_name"]\n'
        "}"
    )
    rep = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(grid_path)},
        {"type": "text", "text": prompt},
    ]}], mode="text", max_new_tokens=750)
    parsed = _extract_json(rep.text) or {}
    return dict(
        blind_recognition=blind,
        score=float(parsed.get("score_1_to_10", 5.0)),
        critique=str(parsed.get("critique", ""))[:240],
        replace=sanitize_strokes(parsed.get("replace", [])) if isinstance(parsed, dict) else [],
        add=sanitize_strokes(parsed.get("add", [])) if isinstance(parsed, dict) else [],
        delete=[str(x) for x in parsed.get("delete", [])] if isinstance(parsed, dict) and isinstance(parsed.get("delete"), list) else [],
        raw_reply=rep.text[:400],
    )


def apply_stroke_edits(cur_strokes: list[dict], edit: dict) -> list[dict]:
    """Apply LFM3's replace / delete / add edits to the stroke list."""
    del_set = set(edit.get("delete", []))
    rep_map = {s["name"]: s for s in edit.get("replace", [])}
    out = []
    seen = set()
    for s in cur_strokes:
        nm = s["name"]
        if nm in del_set:
            continue
        if nm in rep_map:
            out.append(rep_map[nm])
        else:
            out.append(s)
        seen.add(nm)
    for s in edit.get("add", []):
        if s["name"] not in seen and len(out) < 16:
            out.append(s)
            seen.add(s["name"])
    # Never allow deleting all strokes
    return out if len(out) >= 2 else cur_strokes


def lfm3_ab_judge(lm, subject: str, img_a: Path, img_b: Path) -> tuple[str, str]:
    rep = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(img_a)},
        {"type": "image", "image": str(img_b)},
        {"type": "text", "text": (
            f"Compare these two minimalist ink drawings of {subject} (first is A, second is B). "
            f"Which one looks more clearly like {subject} and more artful? Answer A or B first, then one short sentence."
        )},
    ]}], mode="text", max_new_tokens=60)
    txt = rep.text.strip()
    winner = "B" if re.match(r"^\s*(?:image\s*)?B\b", txt, flags=re.I) else "A"
    return winner, txt


def run_freehand_studio(subject: str, rounds: int = 5, resume: bool = False):
    from lfm3_core import Lfm3

    slug = slugify(subject)
    sdir = FREE_DIR / slug
    sdir.mkdir(parents=True, exist_ok=True)
    state_path = sdir / "state.json"
    fw_path = sdir / "hand_fast_weights_sim.json"
    step_model = AdaptiveStepModel.load(fw_path)

    print("Loading LFM3-Omni-2B on GPU...")
    lm = Lfm3().load()
    print(f"Loaded in {lm.load_seconds:.1f}s ({lm.vram_gb():.2f} GB VRAM).")

    if resume and state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        title = st["title"]
        best_strokes = st["best_strokes"]
        best_score = float(st["best_score"])
        best_img = sdir / st["best_image"]
        journal = st["journal"]
        start_round = len(journal) + 1
        cur_strokes = st.get("next_strokes", best_strokes)
        print(f"Resuming '{subject}' from round {start_round} (best score {best_score}/10, {len(best_strokes)} strokes).")
    else:
        cur_strokes, title = lfm3_invent_initial(lm, subject)
        best_strokes = cur_strokes
        best_score = -1.0
        best_img = None
        journal = []
        start_round = 1
        print(f"\n[LFM3 Template-Free Invention] Title: {title!r} | {len(cur_strokes)} raw strokes invented from scratch!")

    for r in range(start_round, start_round + rounds):
        print(f"\n--- Template-Free Round {r} ({len(cur_strokes)} strokes) ---")
        specs = dicts_to_specs(cur_strokes)
        t0 = time.perf_counter()
        sim_res = run_strokes(specs, sim=True, step_model=step_model, seed=r)
        dt = time.perf_counter() - t0
        step_model.save_atomic(fw_path)

        errs = [s["mean_err_px"] for s in sim_res["stroke_results"] if s["mean_err_px"] is not None]
        mean_err = float(np.mean(errs)) if errs else float("nan")
        print(f"  W1 sim finished={sim_res['finished']} in {dt:.1f}s | cmds={sim_res['total_commands']} | "
              f"err={mean_err:.1f}px | online_updates={sim_res['adaptive_updates']}")

        img_path = sdir / f"round_{r:02d}.png"
        blind_path = sdir / f"round_{r:02d}_blind.png"
        grid_path = sdir / f"round_{r:02d}_grid.png"
        render_ink_artwork(
            sim_res["drawn_strokes"], img_path,
            title=title,
            subtitle=f"Template-Free Round {r} · Invented by LFM3-Omni-2B · Drawn by W1 Circuit ({sim_res['total_commands']} cmds)",
            size=1024,
        )
        # Clean caption-free image for honest blind recognition (so vision cannot read the title text)
        render_ink_artwork(sim_res["drawn_strokes"], blind_path, size=768)
        render_ink_artwork(
            sim_res["drawn_strokes"], grid_path,
            grid=True, planned_specs=specs, show_planned=True, size=768,
        )

        edit = lfm3_visual_critique_and_edit(lm, subject, blind_path, grid_path, cur_strokes, r)
        print(f"  [Blind Recognition] {edit['blind_recognition']!r} | Score: {edit['score']}/10")
        print(f"  [Critique] {edit['critique']}")
        print(f"  [Raw Edits] replace={len(edit['replace'])}, add={len(edit['add'])}, delete={len(edit['delete'])}")

        if best_img is None:
            keep, ab_note = True, "initial freehand invention"
        else:
            winner, ab_note = lfm3_ab_judge(lm, subject, best_img, img_path)
            keep = (winner == "B")
            print(f"  [Pairwise A/B] Winner={winner} ({ab_note}) -> {'KEEP new' if keep else 'KEEP previous best'}")

        if keep:
            best_strokes = cur_strokes
            best_score = edit["score"]
            best_img = img_path

        next_strokes = apply_stroke_edits(best_strokes, edit)
        journal.append(dict(
            round=r,
            n_strokes=len(cur_strokes),
            commands=sim_res["total_commands"],
            mean_err_px=round(mean_err, 2),
            blind_recognition=edit["blind_recognition"],
            score=edit["score"],
            critique=edit["critique"],
            edits=dict(replace=len(edit["replace"]), add=len(edit["add"]), delete=len(edit["delete"])),
            ab_note=ab_note,
            kept_as_best=keep,
            image=img_path.name,
        ))

        save_json_atomic(state_path, dict(
            updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            subject=subject,
            slug=slug,
            title=title,
            best_score=best_score,
            best_image=best_img.name,
            best_strokes=best_strokes,
            next_strokes=next_strokes,
            journal=journal,
        ))
        cur_strokes = next_strokes

    print(f"\nTemplate-free studio done! Best: {best_img} (score {best_score}/10)")


def run_freehand_real(slug: str, port: str = "COM5"):
    """Draw the winning template-free artwork LIVE on the real ULX3S board!"""
    from lfm3_core import Lfm3

    sdir = FREE_DIR / slug
    st = json.loads((sdir / "state.json").read_text(encoding="utf-8"))
    specs = dicts_to_specs(st["best_strokes"])
    fw_path = sdir / "hand_fast_weights_real.json"
    step_model = AdaptiveStepModel.load(fw_path)

    print(f"=== REAL ULX3S TEMPLATE-FREE DRAW: {st['title']!r} ({len(specs)} strokes) on {port} ===")
    t0 = time.perf_counter()
    res = run_strokes(specs, sim=False, port=port, latency=0.10, step_model=step_model, time_limit=240.0)
    dt = time.perf_counter() - t0
    step_model.save_atomic(fw_path)

    final_img = sdir / f"{slug}_real_board.png"
    diag_img = sdir / f"{slug}_real_board_diagnostic.png"
    render_ink_artwork(
        res["drawn_strokes"], final_img,
        title=st["title"],
        subtitle=f"100% Template-Free (LFM3-Omni-2B) · Drawn Live on ULX3S ({res['board']}) · {res['total_commands']} cmds · {dt:.1f}s",
        size=1200,
    )
    render_ink_artwork(
        res["drawn_strokes"], diag_img,
        title=f"{st['title']} (LFM3 Raw Strokes vs. Real ULX3S Wires)",
        subtitle=f"Online fast-weight updates={step_model.updates} · fps={res['frames_per_s']}",
        size=1024, grid=True, planned_specs=specs, show_planned=True,
    )

    lm = Lfm3().load()
    blind = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(final_img)},
        {"type": "text", "text": "What does this ink drawing show? Answer in 2-6 words."},
    ]}], mode="text", max_new_tokens=20).text.strip()

    out = dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        subject=st["subject"],
        title=st["title"],
        blind_recognition_real_board=blind,
        seconds=round(dt, 1),
        frames_per_s=res["frames_per_s"],
        worst_lag_ms=res["worst_lag_ms"],
        commands=res["total_commands"],
        online_updates=step_model.updates,
        stroke_results=res["stroke_results"],
        final_image=final_img.name,
        diagnostic_image=diag_img.name,
    )
    save_json_atomic(sdir / "real_board_result.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "stroke_results"}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("draw")
    p1.add_argument("--subject", default="a sitting cat")
    p1.add_argument("--rounds", type=int, default=4)
    p1.add_argument("--resume", action="store_true")
    p2 = sub.add_parser("real")
    p2.add_argument("--slug", default="a_sitting_cat")
    p2.add_argument("--port", default="COM5")
    a = ap.parse_args()
    if a.cmd == "draw":
        run_freehand_studio(a.subject, rounds=a.rounds, resume=a.resume)
    else:
        run_freehand_real(a.slug, port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
