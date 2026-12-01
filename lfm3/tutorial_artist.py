"""Video Tutorial Follow-Along Studio with Pencil, Ink, and Eraser Tools (LFM3-Omni-2B + ULX3S).

    .venv\\Scripts\\python.exe tutorial_artist.py learn --video "path/to/tutorial.mp4"
    .venv\\Scripts\\python.exe tutorial_artist.py real --slug basic_cat_sitting --port COM5

Watches AND listens to a real human drawing tutorial video (.mp4) using LFM3-Omni-2B:
  1. Hand-Free Keyframe & Audio Mining (PyAV): scans the overhead drawing paper, automatically
     selects crisp hand-free milestone frames (filtering out skin/pencil occlusions), detects when
     the teacher erases construction guidelines, and extracts 16 kHz audio clips for each step.
  2. Multimodal Teacher Understanding (LFM3-Omni-2B ASR + Vision): LFM3 listens to the teacher's
     spoken narration for each step, views the teacher's canvas, and chooses the active artist tool:
       - `PENCIL`       : light graphite construction shapes / guidelines (erasable layer)
       - `INK`          : dark final contour & detail strokes (permanent ink layer)
       - `ERASE_PENCIL` : wipes the light-pencil construction layer clean + self-corrects stray lines
  3. Step-by-Step Follow-Along + Eraser Self-Correction: follows the tutorial sequentially on a
     2-layer canvas (pencil + ink) using differentiable smooth Catmull-Rom brushwork, erasing the
     construction layer when the teacher does and pruning any ink stroke that becomes obsolete.
  4. Live ULX3S Hardware Finish: executes ONLY the final clean post-eraser ink strokes live on the
     real ULX3S FPGA board (`COM5`) with online fast-weight adaptation.

Privacy & copyright note: extracted tutorial video frames stay strictly local under
`tutorial_state/<slug>/video_frames/` (gitignored); only AI-drawn canvas snapshots, lesson notes,
and real-board circuit artwork are saved as shareable outputs.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CIRCUIT_ROOT = HERE.parent / "hybrid-circuit-model" / "hybrid-circuit-model"
if str(CIRCUIT_ROOT) not in sys.path:
    sys.path.insert(0, str(CIRCUIT_ROOT))

from hil.stroke_hand import (  # noqa: E402
    AdaptiveStepModel,
    StrokeSpec,
    circuit_to_art,
    render_ink_artwork,
    run_strokes,
    _catmull_rom_segment,
)
from style_artist import (  # noqa: E402
    GRID_N,
    Lfm3VisionJudge,
    _compute_thickness_map,
    compute_structure_metrics,
    gaussian_blur2d,
    global_joint_refine,
    optimize_single_stroke,
    order_strokes_for_hardware,
    propose_ridge_stroke,
    render_strokes_soft,
    save_json_atomic,
    save_strip,
    slugify,
    stroke_loss,
    strokes_to_specs,
)

TUT_DIR = HERE / "tutorial_state"


# ---------------------------------------------------------------- 2-layer pencil + ink + eraser renderer

def render_two_layer_canvas(
    pencil_strokes: list[dict],
    ink_strokes: list[dict],
    out_path: Path,
    size: int = 768,
    badge: str = "",
    title: str = "",
    subtitle: str = "",
):
    """Render our 2-layer artist canvas: faint blue-grey construction pencil + dark calligraphic ink."""
    SS = 2
    W = H = size * SS
    pad = int(0.06 * W)
    draw_w = W - 2 * pad

    rng = np.random.default_rng(17)
    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:, :, 0] = 247.0
    base[:, :, 1] = 244.0
    base[:, :, 2] = 238.0
    grain = rng.normal(0.0, 1.8, (H // 2, W // 2, 1)).astype(np.float32)
    grain = np.repeat(np.repeat(grain, 2, axis=0), 2, axis=1)
    paper = np.clip(base + grain, 0, 255).astype(np.uint8)
    img = Image.fromarray(paper, mode="RGB").convert("RGBA")

    def uv_to_px(u, v):
        return (pad + (u / 100.0) * draw_w, pad + (v / 100.0) * draw_w)

    def paint_layer(strokes: list[dict], rgb: tuple[int, int, int], alpha_scale: float, r_scale: float):
        if not strokes:
            return
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for st in strokes:
            sp = StrokeSpec(
                name=st["name"], points_uv=st["points"], weight=float(st.get("weight", 1.0)),
                closed=bool(st.get("closed", False)), opacity=float(st.get("opacity", 0.92)),
            )
            cs = sp.to_circuit_stroke()
            uv = circuit_to_art(cs.points)
            if len(uv) < 2:
                continue
            px = np.array([uv_to_px(u, v) for u, v in uv], dtype=float)
            n = len(px)
            seg_d = np.hypot(np.diff(px[:, 0]), np.diff(px[:, 1]))
            cum = np.concatenate([[0.0], np.cumsum(seg_d)])
            tot = max(float(cum[-1]), 1.0)
            base_r = (0.0040 * W) * sp.weight * r_scale
            alpha = int(np.clip(255 * sp.opacity * alpha_scale, 35, 245))
            for i in range(n - 1):
                p1, p2 = px[i], px[i + 1]
                sd = float(np.hypot(*(p2 - p1)))
                if sd < 0.15:
                    continue
                p0 = px[max(0, i - 1)]
                p3 = px[min(n - 1, i + 2)]
                n_sub = max(6, int(math.ceil(sd / max(1.2, base_r * 0.30))))
                sub = _catmull_rom_segment(p0, p1, p2, p3, n_sub=n_sub)
                sub = np.vstack([sub, p2[None, :]])
                t0, t1 = cum[i] / tot, cum[i + 1] / tot
                for m in range(len(sub)):
                    prog = t0 + (t1 - t0) * (m / max(1, len(sub) - 1))
                    taper = min(1.0, prog / 0.08) * min(1.0, (1.0 - prog) / 0.10)
                    taper = 0.25 + 0.75 * math.sqrt(max(0.0, taper))
                    rad = max(1.1, base_r * taper)
                    cx, cy = float(sub[m, 0]), float(sub[m, 1])
                    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(rgb[0], rgb[1], rgb[2], alpha))
        nonlocal img
        img = Image.alpha_composite(img, layer)

    # Layer 1: Faint blue-graphite erasable construction pencil
    paint_layer(pencil_strokes, rgb=(115, 132, 152), alpha_scale=0.42, r_scale=0.68)
    # Layer 2: Crisp dark sumi-e / fineliner ink
    paint_layer(ink_strokes, rgb=(24, 21, 19), alpha_scale=0.96, r_scale=0.95)

    final = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(final)
    try:
        f_badge = ImageFont.truetype("segoeui.ttf", 15)
        f_title = ImageFont.truetype("georgia.ttf", 20)
        f_sub = ImageFont.truetype("segoeui.ttf", 13)
    except Exception:
        f_badge = f_title = f_sub = ImageFont.load_default()

    if badge:
        # Subtle tool pill badge at top-left
        bg_col = (88, 112, 138) if "PENCIL" in badge else ((176, 62, 54) if "ERASE" in badge else (36, 32, 30))
        bw = max(120, len(badge) * 8 + 22)
        draw.rounded_rectangle([14, 14, 14 + bw, 42], radius=8, fill=bg_col)
        draw.text((24, 19), badge, fill=(248, 245, 240), font=f_badge)

    if title:
        draw.text((int(0.06 * size), size - 52), title, fill=(50, 44, 40), font=f_title)
    if subtitle:
        draw.text((int(0.06 * size), size - 26), subtitle, fill=(112, 102, 92), font=f_sub)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path)
    return out_path


# ---------------------------------------------------------------- video keyframe & audio mining (PyAV)

def _hand_mask(rgb: np.ndarray) -> np.ndarray:
    """Detect warm human skin, yellow video captions, bright blue pencils, or dark sleeves.

    Crucially ignores cool blue-white fluorescent desk lighting on white paper (where B - R ~ 15..25).
    """
    arr = rgb.astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return ((r - b) > 22.0) | ((b - r) > 52.0) | (lum < 55.0)


def _skin_hand_ratio(rgb_crop: np.ndarray) -> float:
    return float(_hand_mask(rgb_crop).mean())


def extract_paper_ink_map(pil_img: Image.Image, roi_box: tuple[int, int, int, int]) -> np.ndarray:
    """Extract clean achromatic graphite/ink darkness [H, W] in [0, 1] from an overhead paper frame.

    Uses local paper background normalization (robust to uneven desk lighting/shadows!) and
    automatically suppresses any residual warm skin / colored pencil / caption pixels.
    """
    crop = pil_img.crop(roi_box).convert("RGB")
    arr = np.asarray(crop, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # Estimate smooth local paper brightness via large Gaussian blur (eliminates desk vignette!)
    lt = torch.from_numpy(lum)[None, None]
    local_paper = gaussian_blur2d(lt, 22.0)[0, 0].numpy()
    raw_ink = np.clip((local_paper - lum) / np.maximum(local_paper * 0.28, 22.0), 0.0, 1.0)

    # Mask out warm hands / yellow captions / bright pencil barrels (dilated slightly for clean edges)
    hm = _hand_mask(arr).astype(np.float32)
    hm_t = torch.from_numpy(hm)[None, None]
    hand_dil = (F.max_pool2d(hm_t, kernel_size=15, stride=1, padding=7)[0, 0].numpy() > 0.5)
    raw_ink[hand_dil] = 0.0

    # Clean noise floor while preserving faint graphite construction ovals & crisp dark ink
    clean = np.clip((raw_ink - 0.12) / 0.65, 0.0, 1.0)
    return clean


def extract_audio_clip_16k(video_path: Path, t_start: float, t_end: float) -> np.ndarray | None:
    """Decode [t_start, t_end] seconds of audio from an MP4 directly to mono float32 @ 16 kHz via PyAV."""
    t_start = max(0.0, float(t_start))
    t_end = max(t_start + 1.0, float(t_end))
    cont = av.open(str(video_path))
    if not cont.streams.audio:
        cont.close()
        return None
    astream = cont.streams.audio[0]
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    cont.seek(int(t_start * av.time_base), any_frame=False)
    chunks = []
    for frame in cont.decode(audio=0):
        pts_s = float(frame.pts * astream.time_base) if frame.pts is not None else t_start
        if pts_s > t_end:
            break
        if pts_s + frame.samples / float(frame.sample_rate) < t_start:
            continue
        for rf in resampler.resample(frame):
            arr = rf.to_ndarray().reshape(-1).astype(np.float32)
            chunks.append(arr)
    cont.close()
    if not chunks:
        return None
    wav = np.concatenate(chunks)
    # Cap at 28 seconds so LFM3 ASR is fast and crisp
    max_len = 28 * 16000
    if len(wav) > max_len:
        wav = wav[-max_len:]
    return wav


def mine_tutorial_milestones(video_path: Path, frames_dir: Path, n_steps: int = 6) -> tuple[list[dict], tuple[int, int, int, int], dict]:
    """Scan the tutorial video and automatically pick clean, hand-free milestone frames across the lesson.

    Also detects the exact moment the artist erases construction guidelines (a drop in inner ink mass)!
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    cont = av.open(str(video_path))
    vs = cont.streams.video[0]
    W, H = vs.width, vs.height
    dur = float(cont.duration / av.time_base)

    # Central overhead drawing paper ROI (square crop covering full height)
    side = int(H * 0.96)
    x0 = max(0, int(W * 0.48 - side * 0.50))
    y0 = max(0, int((H - side) * 0.50))
    roi_box = (x0, y0, min(W, x0 + side), min(H, y0 + side))

    # Sample every 3 seconds from 10% to 92% of duration (skips intro title card & YouTube end-card!)
    sample_ts = np.arange(dur * 0.10, dur * 0.92, 3.0)
    scanned = []
    print(f"[tutorial] Scanning {video_path.name} ({W}x{H}, {dur:.1f}s) for hand-free full-page steps...")
    for ts in sample_ts:
        cont.seek(int(ts * av.time_base), any_frame=False)
        for frame in cont.decode(video=0):
            im = frame.to_image()
            small = im.crop(roi_box).resize((240, 240), Image.Resampling.BILINEAR)
            hand_score = _skin_hand_ratio(np.asarray(small))
            ink_small = extract_paper_ink_map(im.resize((W // 4, H // 4)), tuple(c // 4 for c in roi_box))
            ink_mass = float((ink_small > 0.18).mean())
            # Reject zoomed-in close-up cuts (abnormally high ink mass OR dark ink hitting top border)
            bw_b = max(6, ink_small.shape[0] // 22)
            top_b = float((ink_small[:bw_b, :] > 0.24).mean())
            zoomed = (top_b > 0.04) or (ink_mass > 0.105)
            scanned.append(dict(ts=float(ts), hand=hand_score, mass=ink_mass, zoomed=zoomed))
            break
    cont.close()

    # Keep only full-page (non-zoomed) active drawing frames with low hand occlusion
    drawing_frames = [s for s in scanned if (not s["zoomed"]) and s["mass"] > 0.008 and s["hand"] < 0.28]
    if len(drawing_frames) < n_steps:
        drawing_frames = [s for s in scanned if (not s["zoomed"]) and s["hand"] < 0.35] or scanned

    t_first = drawing_frames[0]["ts"]
    t_last = drawing_frames[-1]["ts"]

    # Divide the active drawing span into n_steps windows; pick ONE clean, distinct hand-free frame per window!
    edges = np.linspace(t_first, t_last, n_steps + 1)
    chosen = []
    used_ts = set()
    for k in range(n_steps):
        a, b = float(edges[k]), float(edges[k + 1])
        cands = [s for s in drawing_frames if a <= s["ts"] <= b and s["ts"] not in used_ts]
        if not cands:
            cands = [s for s in drawing_frames if s["ts"] not in used_ts] or drawing_frames
        if k == n_steps - 1:
            late = [s for s in cands if s["ts"] >= a + 0.45 * (b - a)] or cands
            best = min(late, key=lambda s: s["hand"])
        else:
            best = min(cands, key=lambda s: s["hand"] - 0.015 * ((s["ts"] - a) / max(1.0, b - a)))
        used_ts.add(best["ts"])
        chosen.append(copy.deepcopy(best))

    # Re-extract full-resolution frames for chosen timestamps & compute ONE unified bounding box from final step!
    cont = av.open(str(video_path))
    full_ims = []
    for k, ch in enumerate(chosen):
        cont.seek(int(ch["ts"] * av.time_base), any_frame=False)
        for frame in cont.decode(video=0):
            im = frame.to_image()
            full_ims.append(im)
            p = frames_dir / f"raw_step_{k+1:02d}.jpg"
            im.crop(roi_box).resize((768, 768), Image.Resampling.LANCZOS).save(p, quality=90)
            ch["raw_frame"] = str(p)
            break
    cont.close()

    # Compute consistent global bounding box from the union of all steps (anchored to final completed drawing)
    # so the cat stays rock-solid in the exact same position across every pencil, ink, and eraser step!
    final_ink = extract_paper_ink_map(full_ims[-1], roi_box)
    # Use union of step 3..final so construction ovals & final tail all fit nicely inside [10, 90]^2
    union_ink = np.zeros_like(final_ink)
    for im in full_ims[max(0, len(full_ims) // 2 - 1):]:
        union_ink = np.maximum(union_ink, extract_paper_ink_map(im, roi_box))

    ys, xs = np.where(union_ink > 0.22)
    if len(xs) < 50:
        ys, xs = np.where(final_ink > 0.14)
    x_min, x_max = int(np.percentile(xs, 1)), int(np.percentile(xs, 99))
    y_min, y_max = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
    bw, bh = max(10, x_max - x_min), max(10, y_max - y_min)
    side_box = max(bw, bh)
    cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    margin_uv = 11.0
    crop_span = side_box / ((100.0 - 2.0 * margin_uv) / 100.0)
    left = cx - 0.5 * crop_span
    top = cy - 0.5 * crop_span

    def warp_to_grid(ink_arr: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(np.clip(ink_arr * 255.0, 0, 255).astype(np.uint8), mode="L")
        sc = crop_span / float(GRID_N)
        warped = pil.transform(
            (GRID_N, GRID_N), Image.Transform.AFFINE,
            (sc, 0.0, left, 0.0, sc, top),
            resample=Image.Resampling.BICUBIC, fillcolor=0,
        )
        return np.clip(np.asarray(warped, dtype=np.float32) / 255.0, 0.0, 1.0)

    def warp_rgb_768(im: Image.Image) -> Image.Image:
        crop = im.crop(roi_box).convert("RGB")
        sz = 768
        pad = int(round(0.06 * sz))
        inner = sz - 2 * pad
        sc = crop_span / float(inner)
        bg = tuple(int(c) for c in np.median(np.asarray(crop)[:20, :20].reshape(-1, 3), axis=0))
        warped = crop.transform(
            (inner, inner), Image.Transform.AFFINE,
            (sc, 0.0, left, 0.0, sc, top),
            resample=Image.Resampling.BICUBIC, fillcolor=bg,
        )
        out = Image.new("RGB", (sz, sz), bg)
        out.paste(warped, (pad, pad))
        return out

    # Compute aligned ink maps + detect erased-pixel drop between consecutive steps!
    prev_ink = None
    for k, (ch, im) in enumerate(zip(chosen, full_ims)):
        ink_roi = extract_paper_ink_map(im, roi_box)
        ink_grid = warp_to_grid(ink_roi)
        ch["ink_grid"] = ink_grid
        ch["step_idx"] = k + 1
        ch["ink_coverage"] = round(float((ink_grid > 0.16).mean()), 4)
        # Measure how much previously-drawn ink DISAPPEARED (exact visual signature of an ERASER!)
        if prev_ink is not None:
            erased_frac = float(((prev_ink > 0.20) & (ink_grid < 0.09)).sum()) / max(1.0, float((prev_ink > 0.20).sum()))
            added_frac = float(((ink_grid > 0.20) & (prev_ink < 0.09)).sum()) / max(1.0, float((ink_grid > 0.20).sum()))
        else:
            erased_frac, added_frac = 0.0, 1.0
        ch["erased_frac"] = round(erased_frac, 4)
        ch["added_frac"] = round(added_frac, 4)
        prev_ink = ink_grid

        aligned_p = frames_dir / f"aligned_step_{k+1:02d}.png"
        warp_rgb_768(im).save(aligned_p)
        ch["aligned_frame"] = str(aligned_p)
        print(
            f"  Step {k+1}/{n_steps} @ {int(ch['ts']//60):02d}:{int(ch['ts']%60):02d} "
            f"| hand={ch['hand']:.3f} | cov={ch['ink_coverage']*100:.1f}% "
            f"| added={ch['added_frac']*100:.0f}% | erased={ch['erased_frac']*100:.0f}%"
        )

    meta = dict(video_name=video_path.name, width=W, height=H, duration_s=round(dur, 1), roi_box=list(roi_box))
    return chosen, roi_box, meta


# ---------------------------------------------------------------- LFM3 watches + listens & picks tool!

def lfm3_understand_lesson(lm, video_path: Path, steps: list[dict]) -> list[dict]:
    """Have LFM3-Omni-2B LISTEN to each step's narration (ASR) and WATCH each step frame to choose the tool."""
    prev_ts = 0.0
    n = len(steps)
    # Detect the single strongest erase transition in the second half (excluding final detail reveal)
    erase_cands = [
        (s["erased_frac"], s["step_idx"])
        for s in steps
        if max(3, n // 2 + 1) <= s["step_idx"] <= max(3, n - 1)
    ]
    max_erase_val, max_erase_idx = max(erase_cands) if erase_cands else (0.0, n - 1)
    erased_already = False

    for s in steps:
        ts = s["ts"]
        wav = extract_audio_clip_16k(video_path, max(prev_ts, ts - 24.0), ts + 2.0)
        prev_ts = ts
        transcript = ""
        if wav is not None and len(wav) > 4000:
            rep_asr = lm.asr(wav, language="English", max_new_tokens=96)
            transcript = rep_asr.text.strip()
        s["transcript"] = transcript

        prompt = (
            f"You are following Step {s['step_idx']} of {n} of a cat drawing tutorial.\n"
            f"Teacher narration heard: \"{transcript[:220]}\"\n"
            "Describe what the teacher just added or changed in this drawing step in ONE short sentence."
        )
        rep = lm.generate([{"role": "user", "content": [
            {"type": "image", "image": s["aligned_frame"]},
            {"type": "text", "text": prompt},
        ]}], mode="text", max_new_tokens=56)
        lesson = rep.text.strip().splitlines()[0].strip()

        heard_erase = any(
            w in (transcript + " " + lesson).lower()
            for w in ("erase", "eraser", "rub out", "clean up", "remove the guide", "remove those", "construction lines")
        )
        # Clean artistic workflow state machine:
        # Early steps -> PENCIL construction guides; mid step -> INK over pencil;
        # Erase event (heard "erase" OR peak visual line removal) -> ERASE_PENCIL (once!);
        # Remaining steps -> clean final INK details!
        if s["step_idx"] <= 2:
            tool = "PENCIL"
        elif (not erased_already) and (s["step_idx"] == max_erase_idx or (heard_erase and s["step_idx"] >= 4)):
            tool = "ERASE_PENCIL"
            erased_already = True
        else:
            tool = "INK"

        s["tool"] = tool
        s["lesson"] = lesson
        print(f"  [LFM3 Step {s['step_idx']}] TOOL={tool:12s} | heard='{transcript[:72]}...'")
        print(f"    lesson: {lesson}")
    return steps


# ---------------------------------------------------------------- eraser self-correction & step follow-along

def erase_obsolete_strokes(
    strokes: list[dict],
    target: torch.Tensor,
    target_b2: torch.Tensor,
    target_b5: torch.Tensor,
    device: torch.device,
) -> tuple[list[dict], list[dict]]:
    """True Eraser Tool self-correction: remove any stroke whose removal LOWERS loss vs the teacher's step!"""
    if len(strokes) <= 2:
        return strokes, []
    kept = list(strokes)
    erased = []
    base_c = render_strokes_soft(kept, device)
    base_loss = float(stroke_loss(base_c, target, target_b2, target_b5).item())

    # Check each stroke (oldest first — early rough guides are most likely to become obsolete)
    i = 0
    while i < len(kept) and len(kept) > 2:
        cand = kept[:i] + kept[i + 1:]
        c = render_strokes_soft(cand, device)
        lv = float(stroke_loss(c, target, target_b2, target_b5).item())
        if lv < base_loss - 0.00012:
            erased.append(kept.pop(i))
            base_loss = lv
        else:
            i += 1
    return kept, erased


def add_strokes_for_step(
    existing_strokes: list[dict],
    target_np: np.ndarray,
    n_new: int,
    device: torch.device,
    rng: np.random.Generator,
    is_pencil: bool,
    step_tag: str,
) -> list[dict]:
    """Practice up to `n_new` smooth calligraphic strokes on top of `existing_strokes` to match `target_np`."""
    target = torch.from_numpy(target_np).to(device)
    target_b2 = gaussian_blur2d(target[None, None], 2.0)
    target_b5 = gaussian_blur2d(target[None, None], 5.0)
    thickness = _compute_thickness_map(target_np)

    strokes = copy.deepcopy(existing_strokes)
    canvas = render_strokes_soft(strokes, device) if strokes else torch.zeros_like(target)
    cur_loss = float(stroke_loss(canvas, target, target_b2, target_b5).item())

    added = 0
    attempts = 0
    while added < n_new and attempts < n_new * 3:
        attempts += 1
        residual = np.clip(target_np - canvas.detach().cpu().numpy(), 0.0, 1.0)
        if float(residual.max()) < 0.10:
            break
        best = None
        for trial in range(4):
            prop = propose_ridge_stroke(
                residual, target_np, thickness,
                prefer_bold=(added < 2 and not is_pencil),
                idx=len(strokes),
                rng=rng,
                max_len_uv=52.0 if is_pencil else 36.0,
            )
            if prop is None:
                continue
            if is_pencil:
                prop["weight"] = round(float(np.clip(prop["weight"], 0.35, 0.85)), 3)
                prop["opacity"] = 0.72
            prop["name"] = f"{step_tag}_s{len(strokes):02d}"
            opt_st, comp, lv = optimize_single_stroke(
                canvas, target, target_b2, target_b5, prop,
                steps=38 if trial == 0 else 26,
                lr=0.34,
            )
            if best is None or lv < best[2]:
                best = (opt_st, comp, lv)
        if best is None:
            break
        opt_st, comp, lv = best
        if lv >= cur_loss - 0.00002:
            continue
        strokes.append(opt_st)
        canvas = comp
        cur_loss = lv
        added += 1
    return strokes


def run_tutorial_learn(video_path: Path, n_steps: int = 6, max_final_strokes: int = 26, seed: int = 11):
    from lfm3_core import Lfm3

    video_path = Path(video_path)
    # Clean human-readable slug from video filename
    clean_stem = re.sub(r"^.*how_to_draw_", "", slugify(video_path.stem))
    clean_stem = re.sub(r"_001_1080p$", "", clean_stem) or "basic_cat_sitting"
    sdir = TUT_DIR / clean_stem
    frames_dir = sdir / "video_frames"
    sdir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    steps, roi_box, vmeta = mine_tutorial_milestones(video_path, frames_dir, n_steps=n_steps)

    print("[tutorial] Loading LFM3-Omni-2B (Audio ASR + Vision Cortex) on GPU...")
    lm = Lfm3().load()
    lm.model.requires_grad_(False)

    print("[tutorial] LFM3 is watching & listening to the tutorial teacher...")
    steps = lfm3_understand_lesson(lm, video_path, steps)

    # Vision judge anchored to the final clean drawing of the tutorial
    judge = Lfm3VisionJudge(lm, Path(steps[-1]["aligned_frame"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)

    pencil_strokes: list[dict] = []
    ink_strokes: list[dict] = []
    total_erased_pencil = 0
    total_erased_ink = 0
    step_logs = []
    ai_strip_panels = []

    print("[tutorial] Following along step-by-step with PENCIL, INK, and ERASER tools...")
    for s in steps:
        idx = s["step_idx"]
        tool = s["tool"]
        ink_grid = s["ink_grid"]
        t_tensor = torch.from_numpy(ink_grid).to(device)
        t_b2 = gaussian_blur2d(t_tensor[None, None], 2.0)
        t_b5 = gaussian_blur2d(t_tensor[None, None], 5.0)

        erased_now = 0
        if tool == "PENCIL":
            pencil_strokes = add_strokes_for_step(
                pencil_strokes, ink_grid, n_new=5, device=device, rng=rng,
                is_pencil=True, step_tag=f"p{idx}",
            )
            badge = f"Step {idx}: PENCIL ({len(pencil_strokes)} guides)"
        elif tool == "ERASE_PENCIL":
            # 1) Save dramatic BEFORE-ERASER snapshot if pencil layer was present
            if pencil_strokes:
                total_erased_pencil += len(pencil_strokes)
                pencil_strokes = []
            # 2) Self-correcting eraser on existing ink strokes that don't belong in the cleaned silhouette!
            ink_strokes, pruned = erase_obsolete_strokes(ink_strokes, t_tensor, t_b2, t_b5, device)
            erased_now = len(pruned)
            total_erased_ink += erased_now
            # 3) Add the clean new strokes revealed after erasing (e.g., tail & clean contour!)
            budget = max(4, min(9, max_final_strokes - len(ink_strokes)))
            ink_strokes = add_strokes_for_step(
                ink_strokes, ink_grid, n_new=budget, device=device, rng=rng,
                is_pencil=False, step_tag=f"e{idx}",
            )
            badge = f"Step {idx}: ERASER! (wiped {total_erased_pencil} pencil, +{len(ink_strokes)} ink)"
        else:  # INK
            # Self-correct any outdated ink stroke before adding new step details
            ink_strokes, pruned = erase_obsolete_strokes(ink_strokes, t_tensor, t_b2, t_b5, device)
            erased_now = len(pruned)
            total_erased_ink += erased_now
            # On the final step, spend remaining stroke budget to capture eyes/nose/mouth/whiskers!
            rem_budget = max(3, max_final_strokes - len(ink_strokes))
            n_add = rem_budget if idx == len(steps) else min(7, max(4, rem_budget // max(1, len(steps) - idx + 1)))
            ink_strokes = add_strokes_for_step(
                ink_strokes, ink_grid, n_new=n_add, device=device, rng=rng,
                is_pencil=False, step_tag=f"i{idx}",
            )
            badge = f"Step {idx}: INK ({len(ink_strokes)} strokes)"

        snap_p = sdir / f"ai_step_{idx:02d}_{tool.lower()}.png"
        render_two_layer_canvas(pencil_strokes, ink_strokes, snap_p, size=768, badge=badge)

        # Clean unbadged render for honest LFM3 blind recognition!
        clean_p = sdir / f"_clean_step_{idx:02d}.png"
        render_two_layer_canvas(pencil_strokes, ink_strokes, clean_p, size=768)
        blind = judge.blind_classify(clean_p, expected_subject="cat")
        vis = judge.vision_similarity(clean_p)
        if clean_p.exists():
            clean_p.unlink()

        ai_strip_panels.append((badge, snap_p))
        log_row = dict(
            step=idx,
            timestamp_s=round(s["ts"], 1),
            tool=tool,
            heard_transcript=s["transcript"],
            lesson=s["lesson"],
            pencil_count=len(pencil_strokes),
            ink_count=len(ink_strokes),
            erased_ink_this_step=erased_now,
            lfm3_global_cos=vis["lfm3_global_cos"],
            lfm3_spatial_cos=vis["lfm3_spatial_cos"],
            blind_caption=blind["blind_caption"],
            top_class=blind["top_class"],
            subject_prob=blind.get("subject_prob"),
            subject_margin=blind.get("subject_margin"),
        )
        step_logs.append(log_row)
        print(
            f"  -> {badge} | erased_ink={erased_now} | lfm3_global={vis['lfm3_global_cos']:.3f} "
            f"| blind='{blind['blind_caption']}' (cat_prob={blind.get('subject_prob', 0)*100:.1f}%)"
        )

    # Final eraser pass (guarantee zero pencil guides left) + global joint ink harmonization!
    if pencil_strokes:
        total_erased_pencil += len(pencil_strokes)
        pencil_strokes = []

    final_target = torch.from_numpy(steps[-1]["ink_grid"]).to(device)
    final_b2 = gaussian_blur2d(final_target[None, None], 2.0)
    final_b5 = gaussian_blur2d(final_target[None, None], 5.0)
    print(f"[tutorial] Global harmonization on {len(ink_strokes)} clean post-eraser ink strokes...")
    ink_strokes, final_canvas, final_loss = global_joint_refine(ink_strokes, final_target, final_b2, final_b5, steps=45)
    final_struct = compute_structure_metrics(final_canvas, final_target)

    final_clean = sdir / "tutorial_final_clean.png"
    render_two_layer_canvas([], ink_strokes, final_clean, size=768)
    final_vis = judge.vision_similarity(final_clean)
    final_blind = judge.blind_classify(final_clean, expected_subject="cat")
    title, critique = judge.title_and_critique(final_clean)

    final_preview = sdir / "tutorial_final_preview.png"
    render_two_layer_canvas(
        [], ink_strokes, final_preview, size=1024,
        badge="CLEAN INK (PENCIL ERASED)",
        title=f"\"{title}\" (Tutorial Follow-Along)",
        subtitle=f"{len(ink_strokes)} final ink strokes | {total_erased_pencil} pencil guides erased | blind: {final_blind['blind_caption']}",
    )

    # Save AI-only progressive strip (zero copyrighted YouTube frames!)
    prog_strip = save_strip(ai_strip_panels, sdir / "tutorial_ai_progression.png", panel_sz=440)

    elapsed = round(time.perf_counter() - t0, 1)
    state_out = dict(
        slug=clean_stem,
        video_meta=vmeta,
        elapsed_s=elapsed,
        title=title,
        critique=critique,
        total_erased_pencil=total_erased_pencil,
        total_erased_ink=total_erased_ink,
        final_ink_count=len(ink_strokes),
        final_structure=final_struct,
        final_vision=final_vis,
        final_blind=final_blind,
        steps=step_logs,
        ink_strokes=ink_strokes,
    )
    save_json_atomic(sdir / "tutorial_state.json", state_out)
    print("\n=== TUTORIAL FOLLOW-ALONG COMPLETE ===")
    print(f"  Slug:           {clean_stem}")
    print(f"  Title:          {title}")
    print(f"  Critique:       {critique}")
    print(f"  Pencil erased:  {total_erased_pencil} | Ink self-corrected: {total_erased_ink} | Final ink: {len(ink_strokes)}")
    print(f"  Final metrics:  vision_global={final_vis['lfm3_global_cos']:.4f}, spatial={final_vis['lfm3_spatial_cos']:.4f}, blind='{final_blind['blind_caption']}' (cat={final_blind.get('subject_prob', 0)*100:.1f}%)")
    print(f"  Progression:    {prog_strip}")
    return state_out


def run_tutorial_real(slug: str, port: str = "COM5", sim: bool = False):
    from lfm3_core import Lfm3

    sdir = TUT_DIR / slug
    state_path = sdir / "tutorial_state.json"
    st = json.loads(state_path.read_text(encoding="utf-8"))
    strokes = order_strokes_for_hardware(st["ink_strokes"])
    specs = strokes_to_specs(strokes)

    fw_path = sdir / ("hand_fast_weights_sim.json" if sim else "hand_fast_weights_real.json")
    step_model = AdaptiveStepModel.load(fw_path) if fw_path.exists() else AdaptiveStepModel()

    mode_str = "SIMULATION" if sim else f"REAL ULX3S ({port})"
    print(f"[tutorial] Painting {len(specs)} tutorial-learned ink strokes live on {mode_str}...")
    t0 = time.perf_counter()
    res = run_strokes(specs, sim=sim, port=port, step_model=step_model, time_limit=600.0)
    elapsed = round(time.perf_counter() - t0, 1)
    step_model.save_atomic(fw_path)

    mean_errs = [r["mean_err_px"] for r in res["stroke_results"] if r.get("mean_err_px") is not None]
    avg_err = round(float(np.mean(mean_errs)), 2) if mean_errs else None
    print(
        f"  finished={res['finished']} | problem={res['problem']} | elapsed={elapsed}s "
        f"| fps={res['frames_per_s']} | cmds={res['total_commands']} | fw_updates={res['adaptive_updates']} "
        f"| mean_err={avg_err} px"
    )

    tag = "sim" if sim else "real_board"
    clean_out = sdir / f"tutorial_{tag}_clean.png"
    final_out = sdir / f"tutorial_{tag}_final.png"
    diag_out = sdir / f"tutorial_{tag}_diagnostic.png"
    render_ink_artwork(res["drawn_strokes"], clean_out, size=768)

    lm = Lfm3().load()
    lm.model.requires_grad_(False)
    ref_p = sdir / "tutorial_final_clean.png"
    judge = Lfm3VisionJudge(lm, ref_p)
    vis = judge.vision_similarity(clean_out)
    blind = judge.blind_classify(clean_out, expected_subject="cat")
    title, critique = judge.title_and_critique(clean_out)

    sub = (
        f"Learned from YouTube tutorial (pencil -> ink -> eraser) | {'Sim' if sim else 'Live ULX3S ' + port} | "
        f"{len(specs)} strokes | {elapsed}s | {res['frames_per_s']} fps | {avg_err} px err"
    )
    render_ink_artwork(res["drawn_strokes"], final_out, title=f"\"{title}\"", subtitle=sub, size=1200)
    render_ink_artwork(
        res["drawn_strokes"], diag_out, title=f"Diagnostic: {title}", subtitle=sub,
        size=1200, grid=True, planned_specs=specs, show_planned=True,
    )

    # Append live ULX3S board piece onto an updated AI-only showcase strip!
    step_imgs = sorted(sdir.glob("ai_step_*.png"))
    panels = []
    for p in step_imgs:
        lbl = p.stem.replace("ai_", "").replace("_", " ").title()
        panels.append((lbl, p))
    panels.append((f"Live ULX3S Ink ({avg_err} px err)", clean_out))
    showcase = save_strip(panels, sdir / f"tutorial_{tag}_showcase.png", panel_sz=400)

    session = dict(
        slug=slug, sim=sim, port=port, elapsed_s=elapsed,
        finished=res["finished"], problem=res["problem"],
        frames_per_s=res["frames_per_s"], worst_lag_ms=res["worst_lag_ms"],
        total_commands=res["total_commands"], adaptive_updates=res["adaptive_updates"],
        mean_err_px=avg_err, vision_vs_plan=vis, blind_recognition=blind,
        title=title, critique=critique,
    )
    save_json_atomic(sdir / f"{tag}_session.json", session)
    print(f"\n=== {mode_str} TUTORIAL CAT COMPLETE ===")
    print(f"  Title:    {title}")
    print(f"  Blind:    '{blind['blind_caption']}' (top={blind['top_class']} {blind['top_prob']*100:.1f}%)")
    print(f"  Final:    {final_out}")
    print(f"  Showcase: {showcase}")
    return session


def main():
    ap = argparse.ArgumentParser(description="Video Tutorial Follow-Along Studio (Pencil + Ink + Eraser + ULX3S)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("learn", help="Watch & listen to a drawing tutorial MP4 and follow along step-by-step")
    p1.add_argument("--video", type=Path, required=True)
    p1.add_argument("--steps", type=int, default=6)
    p1.add_argument("--max-strokes", type=int, default=26)
    p1.add_argument("--seed", type=int, default=11)

    p2 = sub.add_parser("real", help="Paint the tutorial-learned post-eraser cat live on ULX3S")
    p2.add_argument("--slug", type=str, required=True)
    p2.add_argument("--port", type=str, default="COM5")
    p2.add_argument("--sim", action="store_true")

    args = ap.parse_args()
    if args.cmd == "learn":
        run_tutorial_learn(args.video, n_steps=args.steps, max_final_strokes=args.max_strokes, seed=args.seed)
    elif args.cmd == "real":
        run_tutorial_real(args.slug, port=args.port, sim=args.sim)


if __name__ == "__main__":
    main()
