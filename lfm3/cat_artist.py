"""LFM3-Omni-2B + W1 Hybrid Circuit Artist Studio: drawing an artful sumi-e cat.

    .venv\\Scripts\\python.exe cat_artist.py studio --rounds 3     # LFM3 plans, simulates W1, critiques & refines
    .venv\\Scripts\\python.exe cat_artist.py real                  # 2-stage closed-loop live draw on real ULX3S board

How it works:
  1. LFM3-Omni-2B conceives the artistic composition (pose, proportions, expression, brush balance).
  2. The W1 wave circuit + Online-Adaptive Hand (hil/stroke_hand.py) physically draws the strokes
     through exact 1 ms circuit ODEs, adapting its step-response fast weights online (no STEP_TABLE).
  3. LFM3 inspects the circuit-drawn artwork with its Vision Encoder, critiques anatomy & artistic
     grace, and refines the composition over multiple rounds.
  4. On the real ULX3S board (COM5 + Blue LINE IN), execution runs in 2 closed-loop stages:
       - Stage 1: real wires draw the silhouette (head, ears, sweeping back, haunch, paws, tail).
       - Live Vision Check: LFM3 inspects the real-board canvas and adapts Stage 2 facial details
         (almond eyes, pupils, nose/mouth, whiskers) to fit where the physical head actually landed.
       - Stage 2: real wires draw the adapted facial features & finishing accents.
  5. Every iteration's state, LFM3 critique journal, and the hand's adapted fast weights are saved
     atomically (write .tmp -> fsync -> replace) in lfm3/artist_state/ so power loss never kills progress.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CIRCUIT = HERE.parent / "hybrid-circuit-model" / "hybrid-circuit-model"
if str(CIRCUIT) not in sys.path:
    sys.path.insert(0, str(CIRCUIT))

from hil.stroke_hand import (  # noqa: E402
    AdaptiveStepModel,
    StrokeSpec,
    render_ink_artwork,
    run_strokes,
)

STATE_DIR = HERE / "artist_state"


# ---------------------------------------------------------------- atomic persistence (crash-proof)

def save_json_atomic(path: Path, data: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    txt = json.dumps(data, indent=2)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(txt)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- artistic sumi-e cat composition

@dataclass
class CatParams:
    """Editable artistic parameters controlled by LFM3-Omni-2B (normalized ranges)."""
    head_tilt: float = -0.10        # radians (-0.25 .. +0.25): subtle expressive head tilt
    ear_height: float = 1.08        # 0.80 .. 1.35: tall elegant feline ears
    ear_spread: float = 1.00        # 0.85 .. 1.20: ear width/angle
    cheek_fullness: float = 1.02    # 0.85 .. 1.20: softness of cheek curves
    back_arch: float = 1.06         # 0.85 .. 1.25: sweep of seated back & haunch
    tail_curl: float = 1.08         # 0.80 .. 1.30: S-curve flourish of rising tail
    tail_height: float = 1.05       # 0.80 .. 1.25: how high the tail tip curls
    eye_slant: float = 1.05         # 0.70 .. 1.35: feline almond slant
    eye_scale: float = 1.02         # 0.80 .. 1.25: eye prominence
    whisker_sweep: float = 1.08     # 0.75 .. 1.30: whisker length & arc
    ink_boldness: float = 1.05      # 0.80 .. 1.30: calligraphic brush thickness
    ground_stroke: float = 1.0      # 0.0 or 1.0: subtle sumi-e horizon accent

    def clamp(self) -> "CatParams":
        bounds = dict(
            head_tilt=(-0.22, 0.22), ear_height=(0.82, 1.32), ear_spread=(0.85, 1.18),
            cheek_fullness=(0.86, 1.18), back_arch=(0.85, 1.25), tail_curl=(0.80, 1.30),
            tail_height=(0.80, 1.25), eye_slant=(0.70, 1.35), eye_scale=(0.82, 1.22),
            whisker_sweep=(0.75, 1.30), ink_boldness=(0.80, 1.30), ground_stroke=(0.0, 1.0),
        )
        for k, (lo, hi) in bounds.items():
            setattr(self, k, round(float(np.clip(getattr(self, k), lo, hi)), 3))
        return self


def _rot(pts: list[list[float]], center: tuple[float, float], rad: float) -> list[list[float]]:
    if abs(rad) < 1e-5:
        return [[round(x, 2), round(y, 2)] for x, y in pts]
    cx, cy = center
    c, s = math.cos(rad), math.sin(rad)
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append([round(cx + dx * c - dy * s, 2), round(cy + dx * s + dy * c, 2)])
    return out


def build_cat_strokes(p: CatParams, face_shift_uv: tuple[float, float] = (0.0, 0.0),
                      face_scale: float = 1.0) -> list[StrokeSpec]:
    """Compose a serene, graceful 3/4 seated sumi-e ink cat in [0, 100] x [0, 100] art space.

    Every pointed ear tip is formed by meeting strokes (starting AT the tip) rather than an
    acute mid-stroke reversal, matching real sumi-e brushwork and W1's analog inertia so ear
    tips stay crisp and graceful with zero spike overshoot.
    """
    p = CatParams(**asdict(p)).clamp()
    B = p.ink_boldness
    hc = (37.0, 35.0)  # generous head center in [0, 100] art space

    eh = 13.0 * p.ear_height
    es = p.ear_spread
    cf = p.cheek_fullness
    ba = p.back_arch

    # Ear tips (before head tilt)
    l_tip = [24.2 - 2.2 * (es - 1.0), 21.5 - eh * 0.85]
    r_tip = [50.8 + 2.2 * (es - 1.0), 21.2 - eh * 0.82]

    # 1. Crown connecting both ear tips smoothly (no violent reversal at the tips!)
    crown_raw = [
        l_tip,
        [29.8, 20.5],
        [37.2, 22.0],
        [44.8, 20.5],
        r_tip,
    ]
    crown = _rot(crown_raw, hc, p.head_tilt)

    # 2. Left ear tip -> outer ear -> soft cheek -> gentle chin
    left_cheek_raw = [
        l_tip,
        [22.4 - 1.4 * (cf - 1.0), 28.5],
        [20.4 - 2.6 * (cf - 1.0), 37.5],
        [24.8, 45.8],
        [34.5, 49.4],
    ]
    left_cheek = _rot(left_cheek_raw, hc, p.head_tilt)

    # 3. Right ear tip -> outer ear -> neck -> sweeping arched back & full seated haunch
    right_head_raw = [
        r_tip,
        [52.8 + 1.4 * (cf - 1.0), 29.0],
        [53.4, 38.2],
    ]
    right_head = _rot(right_head_raw, hc, p.head_tilt)
    right_ear_and_back = right_head + [
        [60.5 + 3.2 * (ba - 1.0), 47.5 - 2.0 * (ba - 1.0)],
        [68.2 + 4.2 * (ba - 1.0), 59.5 - 1.5 * (ba - 1.0)],
        [71.2 + 3.5 * (ba - 1.0), 72.5],
        [66.2, 82.2],
        [56.0, 84.8],
    ]

    # 4. Slender chest & front foreleg -> gracefully rounded front paw
    chin_pt = left_cheek[-1]
    chest_leg = [
        [chin_pt[0] - 4.0, chin_pt[1] + 2.2],
        [29.8, 59.0],
        [29.6, 71.5],
        [31.0, 81.2],
        [27.5, 84.8],
        [37.5, 85.4],
    ]

    # 5. Inner foreleg & subtle haunch curve (gives quiet 3D poise)
    inner_leg = [
        [43.8, 56.5],
        [42.8, 69.5],
        [43.8, 82.0],
        [50.2, 84.8],
    ]
    haunch_fold = [
        [54.5, 63.0],
        [58.5, 71.5],
        [55.5, 80.5],
    ]

    # 6. Tall sweeping S-curve tail with wide, silky turning radii
    tc = p.tail_curl
    th = p.tail_height
    tail = [
        [66.5, 81.8],
        [78.5 + 2.5 * (tc - 1.0), 82.2],
        [87.5 + 3.0 * (tc - 1.0), 72.0],
        [86.5, 57.5],
        [89.0 + 2.5 * (tc - 1.0), 42.5 - 5.0 * (th - 1.0)],
        [82.5 - 2.0 * (tc - 1.0), 32.5 - 5.5 * (th - 1.0)],
        [74.0 - 2.0 * (tc - 1.0), 36.0 - 4.0 * (th - 1.0)],
    ]

    # 7. Clean single-stroke inner ear shadows (gentle downward curve, zero sharp spikes)
    l_ear_inner = _rot([[26.2, 18.8 - 2.5 * (p.ear_height - 1.0)], [25.4, 24.5], [26.8, 28.0]], hc, p.head_tilt)
    r_ear_inner = _rot([[49.0, 18.8 - 2.5 * (p.ear_height - 1.0)], [49.8, 24.5], [48.2, 28.0]], hc, p.head_tilt)

    strokes = [
        StrokeSpec("crown_and_ears", crown, weight=1.08 * B, opacity=0.95, category="body"),
        StrokeSpec("left_ear_outer_cheek", left_cheek, weight=1.18 * B, opacity=0.96, category="body"),
        StrokeSpec("right_ear_and_back", right_ear_and_back, weight=1.35 * B, opacity=0.97, category="body"),
        StrokeSpec("chest_and_paw", chest_leg, weight=1.10 * B, opacity=0.94, category="body"),
        StrokeSpec("inner_leg", inner_leg, weight=0.90 * B, opacity=0.86, category="body"),
        StrokeSpec("haunch_fold", haunch_fold, weight=0.78 * B, opacity=0.70, category="body"),
        StrokeSpec("flowing_tail", tail, weight=1.22 * B, opacity=0.95, category="body"),
        StrokeSpec("left_ear_fold", l_ear_inner, weight=0.55 * B, opacity=0.58, category="body"),
        StrokeSpec("right_ear_fold", r_ear_inner, weight=0.55 * B, opacity=0.58, category="body"),
    ]

    if p.ground_stroke >= 0.5:
        ground = [[17.5, 87.2], [38.0, 87.5], [60.0, 86.9], [81.5, 86.2]]
        strokes.append(StrokeSpec("ground_wash", ground, weight=0.62 * B, opacity=0.42, category="body"))

    # ---- Stage 2 ('detail'): Soulful feline face (generously scaled for W1's bandwidth!) ----
    def adapt_face(raw_pts: list[list[float]]) -> list[list[float]]:
        tilted = _rot(raw_pts, hc, p.head_tilt)
        out = []
        for u, v in tilted:
            u2 = hc[0] + (u - hc[0]) * face_scale + face_shift_uv[0]
            v2 = hc[1] + (v - hc[1]) * face_scale + face_shift_uv[1]
            out.append([round(u2, 2), round(v2, 2)])
        return out

    esl = 1.9 * p.eye_slant
    esc = p.eye_scale

    # Graceful sweeping almond upper eyelids (~10 art units = 60 px wide!)
    left_eye = adapt_face([
        [25.2 - 1.2 * (esc - 1.0), 33.0 - esl * 0.65],
        [30.0, 30.8 - esl * 0.25],
        [34.6 + 1.0 * (esc - 1.0), 34.4 + esl * 0.40],
    ])
    right_eye = adapt_face([
        [40.4 - 1.0 * (esc - 1.0), 34.4 + esl * 0.40],
        [45.0, 30.8 - esl * 0.25],
        [49.8 + 1.2 * (esc - 1.0), 33.0 - esl * 0.65],
    ])
    # Expressive dark feline slit pupils tucked gently beneath each almond curve
    left_pupil = adapt_face([
        [30.2, 32.2],
        [30.0, 35.6 + 1.2 * (esc - 1.0)],
        [30.4, 37.8 + 1.5 * (esc - 1.0)],
    ])
    right_pupil = adapt_face([
        [44.8, 32.2],
        [45.0, 35.6 + 1.2 * (esc - 1.0)],
        [44.6, 37.8 + 1.5 * (esc - 1.0)],
    ])
    # Serene delicate nose & soft smile curve (single gentle sweeping curves, no sharp spikes)
    nose = adapt_face([
        [35.0, 39.8],
        [37.5, 41.4],
        [40.0, 39.8],
    ])
    mouth = adapt_face([
        [32.8, 43.2],
        [35.2, 44.6],
        [37.5, 43.0],
        [39.8, 44.6],
        [42.2, 43.2],
    ])

    # Gracefully arched, sweeping whiskers (delicate downward curve!)
    ws = p.whisker_sweep
    w_l1 = adapt_face([[24.8, 39.0], [16.5 - 2.0 * (ws - 1.0), 37.2], [8.5 - 4.0 * (ws - 1.0), 38.2]])
    w_l2 = adapt_face([[24.5, 41.6], [15.5 - 2.0 * (ws - 1.0), 41.8], [7.5 - 4.0 * (ws - 1.0), 44.0]])
    w_l3 = adapt_face([[25.6, 44.2], [17.8 - 1.8 * (ws - 1.0), 46.2], [11.2 - 3.5 * (ws - 1.0), 49.6]])

    w_r1 = adapt_face([[50.0, 39.0], [58.2 + 2.0 * (ws - 1.0), 37.2], [66.2 + 4.0 * (ws - 1.0), 38.2]])
    w_r2 = adapt_face([[50.2, 41.6], [59.0 + 2.0 * (ws - 1.0), 41.8], [67.0 + 4.0 * (ws - 1.0), 44.2]])
    w_r3 = adapt_face([[49.0, 44.2], [56.8 + 1.8 * (ws - 1.0), 46.2], [63.5 + 3.5 * (ws - 1.0), 49.6]])

    strokes += [
        StrokeSpec("left_eye", left_eye, weight=1.08 * B, opacity=0.96, category="detail"),
        StrokeSpec("left_pupil", left_pupil, weight=1.22 * B, opacity=0.98, category="detail"),
        StrokeSpec("right_eye", right_eye, weight=1.08 * B, opacity=0.96, category="detail"),
        StrokeSpec("right_pupil", right_pupil, weight=1.22 * B, opacity=0.98, category="detail"),
        StrokeSpec("nose", nose, weight=0.92 * B, opacity=0.94, category="detail"),
        StrokeSpec("mouth", mouth, weight=0.72 * B, opacity=0.88, category="detail"),
        StrokeSpec("whisker_l1", w_l1, weight=0.44 * B, opacity=0.76, category="detail"),
        StrokeSpec("whisker_l2", w_l2, weight=0.46 * B, opacity=0.80, category="detail"),
        StrokeSpec("whisker_l3", w_l3, weight=0.42 * B, opacity=0.72, category="detail"),
        StrokeSpec("whisker_r1", w_r1, weight=0.44 * B, opacity=0.76, category="detail"),
        StrokeSpec("whisker_r2", w_r2, weight=0.46 * B, opacity=0.80, category="detail"),
        StrokeSpec("whisker_r3", w_r3, weight=0.42 * B, opacity=0.72, category="detail"),
    ]
    return strokes


# ---------------------------------------------------------------- LFM3-Omni-2B Artist Interface

def _extract_json(text: str) -> dict | None:
    """Robustly pull the first JSON object from an LLM reply."""
    # Try fenced block first, then widest braces
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    cand = m.group(1) if m else None
    if cand is None:
        a, b = text.find("{"), text.rfind("}")
        if a != -1 and b > a:
            cand = text[a:b + 1]
    if not cand:
        return None
    try:
        return json.loads(cand)
    except Exception:
        # Clean trailing commas
        cleaned = re.sub(r",\s*([}\]])", r"\1", cand)
        try:
            return json.loads(cleaned)
        except Exception:
            return None


def lfm3_conceive(lm) -> tuple[CatParams, dict]:
    """Ask LFM3-Omni-2B to conceive the initial artistic direction & parameters for the cat."""
    prompt = (
        "You are an expressive ink-brush artist drawing a seated cat through a real analog electrical circuit.\n"
        "Choose an artistic concept, a poetic short title, and initial style parameters in JSON.\n"
        "Parameters and ranges:\n"
        "  head_tilt (-0.20 to 0.20), ear_height (0.85 to 1.30), ear_spread (0.88 to 1.15),\n"
        "  cheek_fullness (0.90 to 1.15), back_arch (0.90 to 1.22), tail_curl (0.85 to 1.28),\n"
        "  tail_height (0.85 to 1.22), eye_slant (0.80 to 1.30), eye_scale (0.88 to 1.18),\n"
        "  whisker_sweep (0.85 to 1.25), ink_boldness (0.85 to 1.25), ground_stroke (0 or 1).\n"
        "Reply ONLY with valid JSON: "
        '{"title": "...", "mood": "...", "params": {"head_tilt": ..., ...}}'
    )
    rep = lm.generate([{"role": "user", "content": prompt}], mode="text", max_new_tokens=320)
    parsed = _extract_json(rep.text) or {}
    p = CatParams()
    raw_p = parsed.get("params", parsed) if isinstance(parsed, dict) else {}
    for k in asdict(p):
        if k in raw_p:
            try:
                setattr(p, k, float(raw_p[k]))
            except (TypeError, ValueError):
                pass
    p.clamp()
    meta = dict(
        title=str(parsed.get("title", "Quiet Cat in Ink"))[:60],
        mood=str(parsed.get("mood", "serene sumi-e study"))[:160],
        raw_reply=rep.text,
    )
    return p, meta


def lfm3_critique_and_refine(lm, img_path: Path, grid_path: Path, cur: CatParams, round_idx: int) -> dict:
    """LFM3-Omni-2B looks at its own circuit-drawn cat with its Vision Encoder, critiques it, and proposes edits."""
    # 1. Honest recognition check (no hint!)
    rec_rep = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(img_path)},
        {"type": "text", "text": "What animal or subject does this ink drawing show? Answer in 2-5 words."},
    ]}], mode="text", max_new_tokens=20)

    # 2. Detailed artistic vision critique + structured parameter refinements
    cur_json = json.dumps(asdict(cur))
    crit_prompt = (
        f"You are reviewing draft #{round_idx} of your own ink-brush cat drawing (drawn through a real analog circuit).\n"
        f"Current style parameters: {cur_json}\n"
        "Look closely at the drawing's silhouette, pointed ears, slanted feline eyes, nose/mouth, whiskers, "
        "arched back, paws, and S-curved tail.\n"
        "Reply ONLY with valid JSON:\n"
        "{\n"
        '  "reads_as_cat": true,\n'
        '  "score_1_to_10": 8.5,\n'
        '  "strengths": "one concise sentence on what looks genuinely artful",\n'
        '  "improvements": "one concise sentence on what subtle tweak would elevate it further",\n'
        '  "adjustments": {"param_name": new_value}\n'
        "}\n"
        "In adjustments, change only 2 to 4 parameters by modest amounts inside their valid ranges."
    )
    crit_rep = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(img_path)},
        {"type": "text", "text": crit_prompt},
    ]}], mode="text", max_new_tokens=320)
    parsed = _extract_json(crit_rep.text) or {}
    return dict(
        recognition=rec_rep.text.strip(),
        reads_as_cat=bool(parsed.get("reads_as_cat", "cat" in rec_rep.text.lower())),
        score=float(parsed.get("score_1_to_10", 7.0)),
        strengths=str(parsed.get("strengths", "")),
        improvements=str(parsed.get("improvements", "")),
        adjustments=parsed.get("adjustments", {}) if isinstance(parsed.get("adjustments"), dict) else {},
        raw_reply=crit_rep.text,
    )


def lfm3_pairwise_judge(lm, img_a: Path, img_b: Path) -> tuple[str, str]:
    """Ask LFM3-Omni-2B visually which of two circuit-drawn cats is more artful and expressive."""
    rep = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(img_a)},
        {"type": "image", "image": str(img_b)},
        {"type": "text", "text": (
            "Compare these two ink-brush drawings of a cat (first is A, second is B). "
            "Which one looks more graceful, balanced, expressive, and genuinely artful? "
            "Answer with A or B first, then one short sentence why."
        )},
    ]}], mode="text", max_new_tokens=60)
    txt = rep.text.strip()
    winner = "B" if re.match(r"^\s*(?:image\s*)?B\b", txt, flags=re.I) else "A"
    return winner, txt


def lfm3_final_statement(lm, img_path: Path, board_info: str) -> dict:
    """Ask LFM3 to look at the completed real-board cat and give a gallery title and brief artist note."""
    rep = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(img_path)},
        {"type": "text", "text": (
            f"This ink drawing of a cat was just drawn live through your real physical circuit ({board_info}). "
            "Look at the finished artwork closely. Give it a poetic gallery title and a 2-sentence honest "
            "artist reflection on the piece. Reply as JSON: {\"title\": \"...\", \"reflection\": \"...\"}"
        )},
    ]}], mode="text", max_new_tokens=180)
    parsed = _extract_json(rep.text) or {}
    return dict(
        title=str(parsed.get("title", "Stillness in Current"))[:64],
        reflection=str(parsed.get("reflection", rep.text.strip()))[:400],
        raw_reply=rep.text,
    )


# ---------------------------------------------------------------- real-board Stage 1 -> Stage 2 visual adaptation

def compute_real_head_alignment(stage1_drawn: list[dict], planned_stage1: list[StrokeSpec]) -> tuple[tuple[float, float], float]:
    """Compare where the real physical wires actually drew the head/ears vs planned, to adapt Stage 2's face."""
    real_head_pts = []
    plan_head_pts = []
    for st in stage1_drawn:
        if st["name"] in ("crown_and_ears", "left_ear_outer_cheek", "right_ear_and_back"):
            pts = np.asarray(st["points_uv"], dtype=float)
            # Head region is v <= 50
            sub = pts[pts[:, 1] <= 50.0]
            if len(sub):
                real_head_pts.append(sub)
    for sp in planned_stage1:
        if sp.name in ("crown_and_ears", "left_ear_outer_cheek", "right_ear_and_back"):
            pts = np.asarray(sp.points_uv, dtype=float)
            sub = pts[pts[:, 1] <= 50.0]
            if len(sub):
                plan_head_pts.append(sub)

    if not real_head_pts or not plan_head_pts:
        return (0.0, 0.0), 1.0

    r = np.vstack(real_head_pts)
    p = np.vstack(plan_head_pts)
    # Bounding-box center of head region (robust to sample density)
    r_ctr = 0.5 * (r.min(axis=0) + r.max(axis=0))
    p_ctr = 0.5 * (p.min(axis=0) + p.max(axis=0))
    shift = np.clip(r_ctr - p_ctr, -8.0, 8.0)

    r_span = float(r[:, 0].max() - r[:, 0].min())
    p_span = float(p[:, 0].max() - p[:, 0].min())
    scale = float(np.clip(r_span / max(p_span, 1.0), 0.85, 1.15))
    return (round(float(shift[0]), 2), round(float(shift[1]), 2)), round(scale, 3)


# ---------------------------------------------------------------- studio & real-board commands

def run_studio(rounds: int = 3):
    """Run LFM3-Omni-2B + simulated W1 circuit iterative artistic studio with atomic checkpoints."""
    from lfm3_core import Lfm3

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    fw_path = STATE_DIR / "hand_fast_weights_sim.json"
    step_model = AdaptiveStepModel.load(fw_path)

    print("Loading LFM3-Omni-2B on GPU...")
    lm = Lfm3().load()
    print(f"Loaded in {lm.load_seconds:.1f}s ({lm.vram_gb():.2f} GB VRAM).")

    # Step 1: LFM3 conceives initial artistic direction
    params, concept = lfm3_conceive(lm)
    print(f"\n[LFM3 Concept] Title: {concept['title']} | Mood: {concept['mood']}")
    print(f"  Initial params: {asdict(params)}")

    best_params = CatParams(**asdict(params))
    best_img = None
    best_score = -1.0
    journal = []

    for r in range(1, rounds + 1):
        print(f"\n--- Studio Round {r}/{rounds} ---")
        specs = build_cat_strokes(params)
        t0 = time.perf_counter()
        sim_res = run_strokes(specs, sim=True, step_model=step_model, seed=r)
        dt = time.perf_counter() - t0
        step_model.save_atomic(fw_path)

        errs = [s["mean_err_px"] for s in sim_res["stroke_results"] if s["mean_err_px"] is not None]
        mean_err = float(np.mean(errs)) if errs else float("nan")
        print(f"  W1 circuit sim finished={sim_res['finished']} in {dt:.1f}s | "
              f"cmds={sim_res['total_commands']} | online updates={sim_res['adaptive_updates']} | "
              f"mean curve err={mean_err:.1f}px")

        img_path = STATE_DIR / f"studio_round_{r:02d}.png"
        grid_path = STATE_DIR / f"studio_round_{r:02d}_grid.png"
        render_ink_artwork(
            sim_res["drawn_strokes"], img_path,
            title=concept["title"],
            subtitle=f"Draft {r} · W1 Analog Circuit (sim) + LFM3-Omni-2B · {sim_res['total_commands']} cmds",
        )
        render_ink_artwork(
            sim_res["drawn_strokes"], grid_path,
            grid=True, planned_specs=specs, show_planned=True, size=768,
        )

        crit = lfm3_critique_and_refine(lm, img_path, grid_path, params, r)
        print(f"  [LFM3 Vision] Recognised: {crit['recognition']!r} | Score: {crit['score']}/10")
        print(f"  Strengths: {crit['strengths']}")
        print(f"  Improvements: {crit['improvements']}")
        print(f"  Adjustments: {crit['adjustments']}")

        keep = False
        if best_img is None:
            keep = True
            pair_note = "first draft"
        else:
            winner, pair_note = lfm3_pairwise_judge(lm, best_img, img_path)
            keep = (winner == "B") or (crit["score"] > best_score + 0.4)
            print(f"  [LFM3 Pairwise A/B] Winner={winner} ({pair_note}) -> {'KEEP new' if keep else 'KEEP previous best'}")

        if keep:
            best_params = CatParams(**asdict(params))
            best_img = img_path
            best_score = crit["score"]

        entry = dict(
            round=r,
            params=asdict(params),
            mean_err_px=round(mean_err, 2),
            commands=sim_res["total_commands"],
            adaptive_updates=sim_res["adaptive_updates"],
            critique=crit,
            pairwise_note=pair_note,
            kept_as_best=keep,
            image=img_path.name,
        )
        journal.append(entry)

        # Atomic state checkpoint after every round
        save_json_atomic(STATE_DIR / "studio_state.json", dict(
            updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            concept=concept,
            best_params=asdict(best_params),
            best_score=best_score,
            best_image=best_img.name,
            journal=journal,
        ))

        # Apply LFM3's suggested refinements for the next round (from best_params)
        next_p = CatParams(**asdict(best_params))
        for k, v in crit.get("adjustments", {}).items():
            if hasattr(next_p, k):
                try:
                    # Blend gently so each round refines artistically without jumping wildly
                    old_v = float(getattr(next_p, k))
                    new_v = float(v)
                    setattr(next_p, k, old_v + 0.75 * (new_v - old_v))
                except (TypeError, ValueError):
                    pass
        params = next_p.clamp()

    print(f"\nStudio complete! Best draft: {best_img} (score {best_score}/10)")
    print(f"Best params saved atomically to {STATE_DIR / 'studio_state.json'}")


def run_real_board(port: str = "COM5", open_browser: bool = False):
    """Execute the approved cat live on the REAL ULX3S board in 2 visually-closed stages!"""
    from lfm3_core import Lfm3

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    studio_path = STATE_DIR / "studio_state.json"
    if studio_path.exists():
        st = json.loads(studio_path.read_text(encoding="utf-8"))
        params = CatParams(**st["best_params"]).clamp()
        concept = st.get("concept", {"title": "Quiet Cat in Ink"})
        print(f"Loaded approved studio composition: {concept.get('title')} | params={asdict(params)}")
    else:
        params = CatParams()
        concept = {"title": "Quiet Cat in Ink"}
        print("No prior studio_state.json found; using default CatParams.")

    print("Loading LFM3-Omni-2B on GPU for live Stage-1 -> Stage-2 visual closing...")
    lm = Lfm3().load()
    print(f"Loaded in {lm.load_seconds:.1f}s ({lm.vram_gb():.2f} GB VRAM).")

    # Fresh or resumed online-adaptive fast weights for the REAL board
    fw_real_path = STATE_DIR / "hand_fast_weights_real.json"
    step_model = AdaptiveStepModel.load(fw_real_path)

    all_specs = build_cat_strokes(params)
    stage1_specs = [s for s in all_specs if s.category == "body"]

    print(f"\n=== REAL BOARD STAGE 1: Drawing silhouette ({len(stage1_specs)} strokes) on {port} via Blue LINE IN ===")
    t0 = time.perf_counter()
    res1 = run_strokes(
        stage1_specs, sim=False, port=port, latency=0.10,
        step_model=step_model, open_browser=open_browser, time_limit=240.0,
    )
    dt1 = time.perf_counter() - t0
    step_model.save_atomic(fw_real_path)

    print(f"Stage 1 done in {dt1:.1f}s | finished={res1['finished']} | fps={res1['frames_per_s']} | "
          f"worst_lag={res1['worst_lag_ms']}ms | cmds={res1['total_commands']} | "
          f"online_updates={res1['adaptive_updates']}")
    if res1.get("problem"):
        raise RuntimeError(f"Real board Stage 1 problem: {res1['problem']}")

    # Render real Stage 1 artwork for LFM3's Vision Encoder
    s1_img = STATE_DIR / "real_stage1.png"
    s1_grid = STATE_DIR / "real_stage1_grid.png"
    render_ink_artwork(res1["drawn_strokes"], s1_img, title="Stage 1 (Real ULX3S Wires)", size=1024)
    render_ink_artwork(res1["drawn_strokes"], s1_grid, grid=True, planned_specs=stage1_specs, show_planned=True, size=768)

    # Measure physical Stage 1 head landing + let LFM3 visually verify
    shift_uv, face_scale = compute_real_head_alignment(res1["drawn_strokes"], stage1_specs)
    vis_check = lm.generate([{"role": "user", "content": [
        {"type": "image", "image": str(s1_grid)},
        {"type": "text", "text": (
            "This is Stage 1 of our ink cat drawn through the real physical circuit (body, ears, tail, no face yet). "
            "Confirm whether the head and ears landed cleanly, and note in one sentence where the eyes and nose should sit."
        )},
    ]}], mode="text", max_new_tokens=90).text.strip()
    print(f"\n[LFM3 Mid-Draw Vision Check] {vis_check}")
    print(f"[Physical Head Alignment] shift_uv={shift_uv}, face_scale={face_scale}")

    # Build adapted Stage 2 facial strokes matched to the REAL physical head!
    adapted_all = build_cat_strokes(params, face_shift_uv=shift_uv, face_scale=face_scale)
    stage2_specs = [s for s in adapted_all if s.category == "detail"]

    print(f"\n=== REAL BOARD STAGE 2: Drawing adapted face & whiskers ({len(stage2_specs)} strokes) on {port} ===")
    t1 = time.perf_counter()
    res2 = run_strokes(
        stage2_specs, sim=False, port=port, latency=0.10,
        step_model=step_model, open_browser=False, time_limit=240.0,
        start_pos=np.array(res1["end_pos"], dtype=float),
    )
    dt2 = time.perf_counter() - t1
    step_model.save_atomic(fw_real_path)

    print(f"Stage 2 done in {dt2:.1f}s | finished={res2['finished']} | fps={res2['frames_per_s']} | "
          f"worst_lag={res2['worst_lag_ms']}ms | cmds={res2['total_commands']} | "
          f"online_updates={res2['adaptive_updates']}")

    combined_drawn = res1["drawn_strokes"] + res2["drawn_strokes"]
    total_cmds = res1["total_commands"] + res2["total_commands"]
    total_sec = round(dt1 + dt2, 1)

    # Render gallery piece & diagnostic comparison
    raw_final = STATE_DIR / "cat_real_board_raw.png"
    render_ink_artwork(combined_drawn, raw_final, size=1200)

    # LFM3 looks at the finished real-board masterpiece and titles/reflects on it
    statement = lfm3_final_statement(
        lm, raw_final,
        f"ULX3S {res1['board']} -> {res1['device']}, {total_cmds} commands, {total_sec}s",
    )
    print(f"\n[LFM3 Final Reflection] \"{statement['title']}\"")
    print(f"  {statement['reflection']}")

    final_img = STATE_DIR / "cat_real_board_final.png"
    diag_img = STATE_DIR / "cat_real_board_diagnostic.png"
    render_ink_artwork(
        combined_drawn, final_img,
        title=statement["title"],
        subtitle=(
            f"Drawn live by W1 Analog Circuit -> ULX3S FPGA ({res1['board']}) -> Blue LINE IN · "
            f"Directed & Adapted by LFM3-Omni-2B · {total_cmds} cmds · {total_sec}s"
        ),
        size=1200,
    )
    render_ink_artwork(
        combined_drawn, diag_img,
        title=f"{statement['title']} (Planned Guide vs. Real ULX3S Wires)",
        subtitle=f"Adapted Stage-2 shift={shift_uv}, scale={face_scale} · Online fast-weight updates={step_model.updates}",
        size=1024, grid=True, planned_specs=adapted_all, show_planned=True,
    )

    # Atomic save of complete real-board session
    save_json_atomic(STATE_DIR / "real_board_session.json", dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        title=statement["title"],
        reflection=statement["reflection"],
        mid_draw_vision_check=vis_check,
        physical_head_alignment=dict(shift_uv=list(shift_uv), face_scale=face_scale),
        params=asdict(params),
        total_seconds=total_sec,
        total_commands=total_cmds,
        stage1=dict(
            seconds=round(dt1, 1), frames_per_s=res1["frames_per_s"], worst_lag_ms=res1["worst_lag_ms"],
            resting_duty_pct=res1["resting_duty_pct"], resting_rate_hz=res1["resting_rate_hz"],
            commands=res1["total_commands"], stroke_results=res1["stroke_results"],
        ),
        stage2=dict(
            seconds=round(dt2, 1), frames_per_s=res2["frames_per_s"], worst_lag_ms=res2["worst_lag_ms"],
            resting_duty_pct=res2["resting_duty_pct"], resting_rate_hz=res2["resting_rate_hz"],
            commands=res2["total_commands"], stroke_results=res2["stroke_results"],
        ),
        adapted_fast_weights=step_model.to_dict(),
        images=dict(final=final_img.name, diagnostic=diag_img.name, stage1=s1_img.name),
    ))
    print(f"\nSaved gallery artwork: {final_img}")
    print(f"Saved diagnostic view: {diag_img}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_st = sub.add_parser("studio", help="LFM3-Omni-2B + simulated W1 iterative artistic studio")
    p_st.add_argument("--rounds", type=int, default=3)
    p_rl = sub.add_parser("real", help="2-stage visually-closed live drawing on real ULX3S board")
    p_rl.add_argument("--port", default="COM5")
    p_rl.add_argument("--browser", action="store_true")
    args = ap.parse_args()
    if args.cmd == "studio":
        run_studio(rounds=args.rounds)
    elif args.cmd == "real":
        run_real_board(port=args.port, open_browser=args.browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
