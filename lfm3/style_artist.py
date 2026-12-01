"""Reference-Guided Practicing Sumi-e Painter (LFM3-Omni-2B Vision Cortex + W1 Analog Circuit + ULX3S).

    .venv\\Scripts\\python.exe style_artist.py practice --ref references/ref_sumie_cat.png --strokes 26
    .venv\\Scripts\\python.exe style_artist.py practice --ref references/ref_sumie_cat.png --strokes 26 --resume
    .venv\\Scripts\\python.exe style_artist.py real --slug ref_sumie_cat --port COM5

ZERO hardcoded cat templates! Works on ANY reference ink artwork / sketch:
  1. Reference & Style Analysis: extracts normalized ink density, paper/ink palette, and brush
     thickness statistics automatically from any reference image, centered cleanly inside [12, 88]^2
     for safe physical W1 circuit headroom.
  2. Progressive Blank-Canvas Practice: paints stroke-by-stroke from an empty canvas (bold sweeps
     first -> medium structure -> delicate details). Each stroke is initialized from the unpainted
     residual ink ridge and refined by differentiable multi-scale soft-brush optimization with
     overpaint & W1-curvature regularization.
  3. LFM3-Omni-2B Vision-Cortex Style Alignment: scores practice milestones and runs perceptual
     brushwork polish directly against LFM3's internal ViT + multimodal projector patch embeddings
     (`get_image_features`), plus blind caption-free recognition & artistic critique.
  4. Persistent Practice State & Real ULX3S Hardware Execution: saves atomic checkpoints
     (`practice_state.json`, `style_profile.json`) so practice survives reboots, then executes the
     practiced piece live on the real ULX3S board (`COM5`) with online-adaptive fast weights.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from pathlib import Path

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
)

STYLE_DIR = HERE / "style_state"
GRID_N = 192  # internal differentiable raster size (fast, crisp, exact 0-100 art coords)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48] or "artwork"


def save_json_atomic(path: Path, data: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- reference artwork & style analysis

def _gaussian_kernel1d(sigma: float, device: torch.device) -> torch.Tensor:
    rad = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-rad, rad + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur2d(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian blur on [1, 1, H, W] tensor."""
    if sigma <= 0.15:
        return img
    k = _gaussian_kernel1d(sigma, img.device)
    pad = len(k) // 2
    kh = k.view(1, 1, 1, -1)
    kv = k.view(1, 1, -1, 1)
    out = F.conv2d(F.pad(img, (pad, pad, 0, 0), mode="reflect"), kh)
    out = F.conv2d(F.pad(out, (0, 0, pad, pad), mode="reflect"), kv)
    return out


def sobel_edges(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute normalized Sobel gradients (gx, gy) on [1, 1, H, W]."""
    dev = img.device
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=dev).view(1, 1, 3, 3) / 4.0
    p = F.pad(img, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(p, kx), F.conv2d(p, ky)


def analyze_reference(ref_path: Path, out_dir: Path, margin_uv: float = 11.0) -> tuple[np.ndarray, dict, Path]:
    """Extract normalized [GRID_N, GRID_N] ink field in [0, 1] + style profile from ANY reference image.

    Automatically detects paper tone, normalizes ink contrast, and fits the artwork cleanly into
    [margin_uv, 100 - margin_uv]^2 (preserving aspect ratio) so the W1 analog circuit has headroom.
    """
    ref_path = Path(ref_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(ref_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)  # [H, W, 3]
    H, W, _ = arr.shape

    # Estimate paper RGB from image border pixels (outer 4%)
    b = max(4, int(0.04 * min(H, W)))
    border = np.concatenate([
        arr[:b, :, :].reshape(-1, 3),
        arr[-b:, :, :].reshape(-1, 3),
        arr[:, :b, :].reshape(-1, 3),
        arr[:, -b:, :].reshape(-1, 3),
    ], axis=0)
    paper_rgb = np.median(border, axis=0)

    # Ink darkness = luminance drop below paper tone (robust to cream/warm rice paper)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    paper_lum = float(0.299 * paper_rgb[0] + 0.587 * paper_rgb[1] + 0.114 * paper_rgb[2])
    ink_raw = np.clip((paper_lum - lum) / max(paper_lum * 0.85, 40.0), 0.0, 1.0)
    # Suppress tiny paper grain noise (< 0.07) while preserving delicate grey wash & whiskers
    ink_raw = np.clip((ink_raw - 0.065) / 0.935, 0.0, 1.0)

    # Estimate dark ink RGB from top 5% darkest pixels
    dark_mask = ink_raw > 0.45
    if dark_mask.sum() > 20:
        ink_rgb = np.median(arr[dark_mask], axis=0)
    else:
        ink_rgb = np.array([24.0, 21.0, 19.0], dtype=np.float32)

    # Bounding box of actual ink strokes -> center & aspect-preserving fit into [margin_uv, 100-margin_uv]
    ys, xs = np.where(ink_raw > 0.12)
    if len(xs) < 20:
        raise ValueError(f"Reference image {ref_path} has almost no detectable dark ink strokes.")
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    side = max(bw, bh)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # Target square crop whose span maps to [margin_uv, 100 - margin_uv] on the 0..100 art canvas
    usable = (100.0 - 2.0 * margin_uv) / 100.0
    crop_span = side / usable
    left = cx - 0.5 * crop_span
    top = cy - 0.5 * crop_span

    # Sample centered ink map and centered clean reference RGB image
    def resample_centered(pil_im: Image.Image, target_sz: int, fill_col) -> Image.Image:
        # Affine transform mapping output [0..target_sz] -> input [left..left+crop_span, top..top+crop_span]
        sc = crop_span / float(target_sz)
        # Pillow AFFINE takes inverse mapping (out -> in): x_in = a*x_out + b*y_out + c
        return pil_im.transform(
            (target_sz, target_sz),
            Image.Transform.AFFINE,
            (sc, 0.0, left, 0.0, sc, top),
            resample=Image.Resampling.BICUBIC,
            fillcolor=fill_col,
        )

    ink_pil = Image.fromarray(np.clip(ink_raw * 255.0, 0, 255).astype(np.uint8), mode="L")
    ink_norm_pil = resample_centered(ink_pil, GRID_N, fill_col=0)
    ink_grid = np.asarray(ink_norm_pil, dtype=np.float32) / 255.0
    ink_grid = np.clip(ink_grid, 0.0, 1.0)

    # Save normalized 768x768 reference artwork matching our exact render canvas geometry (pad=0.06!)
    # Note: render_ink_artwork maps u,v in [0,100] -> [0.06*W, 0.94*W], so we place our [0,100] square inside 6% pad.
    ref_norm_path = out_dir / "reference_normalized.png"
    sz_norm = 768
    pad = int(round(0.06 * sz_norm))
    inner = sz_norm - 2 * pad
    pcol = tuple(int(np.clip(round(c), 0, 255)) for c in paper_rgb)
    ref_canvas = Image.new("RGB", (sz_norm, sz_norm), pcol)
    inner_im = resample_centered(img, inner, fill_col=pcol)
    ref_canvas.paste(inner_im, (pad, pad))
    ref_canvas.save(ref_norm_path)

    # Measure local ink thickness via simple iterative erosion (no scipy required!)
    binary = (ink_grid > 0.22).astype(np.float32)
    dist = np.zeros_like(binary)
    cur = binary.copy()
    for step in range(1, 16):
        if cur.sum() == 0:
            break
        dist += cur
        # 3x3 min-pool erosion
        t = torch.from_numpy(cur)[None, None]
        cur = (-F.max_pool2d(-t, kernel_size=3, stride=1, padding=1))[0, 0].numpy()
    nz_dist = dist[dist > 0]
    thick_p50 = float(np.percentile(nz_dist, 50)) if len(nz_dist) else 1.5
    thick_p90 = float(np.percentile(nz_dist, 90)) if len(nz_dist) else 3.0

    profile = dict(
        reference_source=str(ref_path),
        reference_normalized=str(ref_norm_path),
        paper_rgb=[round(float(c), 1) for c in paper_rgb],
        ink_rgb=[round(float(c), 1) for c in ink_rgb],
        ink_coverage=round(float((ink_grid > 0.15).mean()), 4),
        mean_ink_darkness=round(float(ink_grid[ink_grid > 0.15].mean()) if (ink_grid > 0.15).any() else 0.0, 4),
        thickness_p50_px=round(thick_p50, 2),
        thickness_p90_px=round(thick_p90, 2),
        aspect_ratio=round(bw / float(bh), 3),
        grid_n=GRID_N,
        margin_uv=margin_uv,
    )
    save_json_atomic(out_dir / "style_profile.json", profile)
    return ink_grid, profile, ref_norm_path


# ---------------------------------------------------------------- differentiable smooth brushstroke renderer

def _catmull_rom_torch(ctrl: torch.Tensor, n_per_seg: int = 10) -> torch.Tensor:
    """Differentiable uniform Catmull-Rom spline sampling on [M, 2] -> [S, 2]."""
    M = ctrl.shape[0]
    if M == 2:
        t = torch.linspace(0.0, 1.0, max(6, n_per_seg), device=ctrl.device, dtype=ctrl.dtype)[:, None]
        return (1.0 - t) * ctrl[0:1] + t * ctrl[1:2]
    # Phantom endpoints
    p_start = 2.0 * ctrl[0:1] - ctrl[1:2]
    p_end = 2.0 * ctrl[-1:] - ctrl[-2:-1]
    P = torch.cat([p_start, ctrl, p_end], dim=0)  # [M+2, 2]
    t = torch.linspace(0.0, 1.0, n_per_seg, device=ctrl.device, dtype=ctrl.dtype)
    t2 = t * t
    t3 = t2 * t
    # Standard Catmull-Rom basis
    b0 = 0.5 * (-t3 + 2.0 * t2 - t)
    b1 = 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0)
    b2 = 0.5 * (-3.0 * t3 + 4.0 * t2 + t)
    b3 = 0.5 * (t3 - t2)
    chunks = []
    for k in range(M - 1):
        p0, p1, p2, p3 = P[k], P[k + 1], P[k + 2], P[k + 3]
        seg = b0[:, None] * p0 + b1[:, None] * p1 + b2[:, None] * p2 + b3[:, None] * p3
        chunks.append(seg if k == M - 2 else seg[:-1])
    return torch.cat(chunks, dim=0)


def render_single_stroke_soft(
    ctrl_uv: torch.Tensor,
    weight: torch.Tensor,
    opacity: torch.Tensor,
    grid_u: torch.Tensor,
    grid_v: torch.Tensor,
) -> torch.Tensor:
    """Differentiable calligraphic ink map [GRID_N, GRID_N] in [0, 1] for one Catmull-Rom stroke.

    Matches `render_ink_artwork`'s physical radius scale:
      base_r_uv = 0.44 * weight (in 0..100 art units, i.e. 0.0044 * W) with entry/exit brush taper.
    """
    poly = _catmull_rom_torch(ctrl_uv, n_per_seg=8)  # [S, 2]
    a = poly[:-1]  # [E, 2]
    b = poly[1:]   # [E, 2]
    ab = b - a     # [E, 2]
    ab_len2 = (ab * ab).sum(dim=-1).clamp_min(1e-5)  # [E]

    # Segment midpoint normalized progress for calligraphic entry/exit taper
    E = a.shape[0]
    prog = torch.linspace(0.0, 1.0, E, device=ctrl_uv.device, dtype=ctrl_uv.dtype)
    taper = torch.minimum(prog / 0.10, torch.ones_like(prog)) * torch.minimum((1.0 - prog) / 0.12, torch.ones_like(prog))
    taper = 0.25 + 0.75 * torch.sqrt(taper.clamp_min(1e-4))

    # Radius in art [0..100] units (allows both bold sumi-e sweeps and delicate whiskers/eyes)
    rad = (0.48 * weight * taper).clamp(min=0.18, max=3.8)  # [E]

    # Compute exact distance from every pixel to every segment (vectorized in [H, W, E])
    # Restrict compute to the stroke's padded bounding box for ~6x speed!
    H, W = grid_u.shape
    pad_uv = float(rad.max().detach().item()) + 3.5
    umin = max(0, int(math.floor((float(poly[:, 0].min().detach().item()) - pad_uv) / 100.0 * W)))
    umax = min(W, int(math.ceil((float(poly[:, 0].max().detach().item()) + pad_uv) / 100.0 * W)) + 1)
    vmin = max(0, int(math.floor((float(poly[:, 1].min().detach().item()) - pad_uv) / 100.0 * H)))
    vmax = min(H, int(math.ceil((float(poly[:, 1].max().detach().item()) + pad_uv) / 100.0 * H)) + 1)

    canvas = torch.zeros((H, W), device=ctrl_uv.device, dtype=ctrl_uv.dtype)
    if umax <= umin or vmax <= vmin:
        return canvas

    gu = grid_u[vmin:vmax, umin:umax, None]  # [h, w, 1]
    gv = grid_v[vmin:vmax, umin:umax, None]
    au = a[None, None, :, 0]
    av = a[None, None, :, 1]
    abu = ab[None, None, :, 0]
    abv = ab[None, None, :, 1]

    t_proj = (((gu - au) * abu + (gv - av) * abv) / ab_len2[None, None, :]).clamp(0.0, 1.0)
    du = (gu - au) - t_proj * abu
    dv = (gv - av) - t_proj * abv
    dist = torch.sqrt(du * du + dv * dv + 1e-6)  # [h, w, E]

    # Soft smooth ink falloff around stroke radius (sharp core, silky antialiased edge)
    r_exp = rad[None, None, :]
    sharpness = (0.32 + 0.14 * r_exp)
    ink_seg = torch.sigmoid((r_exp - dist) / sharpness)
    ink_patch = ink_seg.max(dim=-1).values * opacity
    canvas[vmin:vmax, umin:umax] = ink_patch
    return canvas


def render_strokes_soft(strokes: list[dict], device: torch.device) -> torch.Tensor:
    """Render full list of strokes into a [GRID_N, GRID_N] ink tensor in [0, 1]."""
    u_lin = torch.linspace(0.0, 100.0, GRID_N, device=device)
    v_lin = torch.linspace(0.0, 100.0, GRID_N, device=device)
    grid_v, grid_u = torch.meshgrid(v_lin, u_lin, indexing="ij")
    canvas = torch.zeros((GRID_N, GRID_N), device=device)
    for st in strokes:
        ctrl = torch.tensor(st["points"], dtype=torch.float32, device=device)
        w = torch.tensor(float(st["weight"]), dtype=torch.float32, device=device)
        op = torch.tensor(float(st.get("opacity", 0.92)), dtype=torch.float32, device=device)
        s_map = render_single_stroke_soft(ctrl, w, op, grid_u, grid_v)
        # Ink compositing (like layered sumi-e washes: 1 - (1 - c)*(1 - s))
        canvas = 1.0 - (1.0 - canvas) * (1.0 - s_map)
    return canvas


# ---------------------------------------------------------------- residual ridge proposal (ZERO templates!)

def _compute_thickness_map(ink: np.ndarray) -> np.ndarray:
    binary = (ink > 0.22).astype(np.float32)
    dist = np.zeros_like(binary)
    cur = binary.copy()
    for _ in range(14):
        if cur.sum() == 0:
            break
        dist += cur
        t = torch.from_numpy(cur)[None, None]
        cur = (-F.max_pool2d(-t, kernel_size=3, stride=1, padding=1))[0, 0].numpy()
    return dist


def propose_ridge_stroke(
    residual: np.ndarray,
    full_ref: np.ndarray,
    thickness_map: np.ndarray,
    prefer_bold: bool,
    idx: int,
    rng: np.random.Generator,
    max_len_uv: float = 52.0,
) -> dict | None:
    """Trace ONE smooth, W1-friendly calligraphic brush stroke along the strongest unpainted ink ridge.

    Completely subject-agnostic: uses only the 2D residual ink image (zero hardcoded geometry).
    """
    H, W = residual.shape
    # Slight blur for bold strokes; razor-sharp blur for fine detail strokes (ears, eyes, whiskers)
    res_t = torch.from_numpy(residual)[None, None]
    smooth_res = gaussian_blur2d(res_t, 1.3 if prefer_bold else 0.55)[0, 0].numpy()

    if prefer_bold:
        # Bold phase favors thick continuous gestures (back, tail, torso)
        score = smooth_res * (0.45 + 0.55 * np.clip(thickness_map / 4.5, 0.0, 2.0))
    else:
        # Detail phase treats thin crisp strokes (ears, eyes, whiskers, paws) equally
        score = smooth_res

    peak_val = float(score.max())
    min_peak = 0.08 if prefer_bold else 0.045
    if peak_val < min_peak:
        return None

    # Pick seed among top residual pixels (adds mild exploration without losing focus)
    thresh = max(min_peak, peak_val * (0.88 if prefer_bold else 0.80))
    cands = np.argwhere(score >= thresh)
    seed_y, seed_x = cands[int(rng.integers(len(cands)))]

    # Trace forward and backward along the residual ridge with gentle curvature constraint
    step_px = 3.2 if prefer_bold else 2.2
    max_steps = int(round((max_len_uv / 100.0 * W) / step_px))

    def sample_bilinear(arr: np.ndarray, x: float, y: float) -> float:
        if x < 1 or x >= W - 2 or y < 1 or y >= H - 2:
            return 0.0
        ix, iy = int(x), int(y)
        fx, fy = x - ix, y - iy
        return (
            (1 - fx) * (1 - fy) * arr[iy, ix]
            + fx * (1 - fy) * arr[iy, ix + 1]
            + (1 - fx) * fy * arr[iy + 1, ix]
            + fx * fy * arr[iy + 1, ix + 1]
        )

    # Pick dominant local ridge angle at seed by scanning 16 directions
    best_ang = 0.0
    best_line = -1.0
    for k in range(16):
        ang = k * math.pi / 16.0
        dx, dy = math.cos(ang), math.sin(ang)
        s = 0.0
        for d in (-6.0, -3.0, 3.0, 6.0):
            s += sample_bilinear(smooth_res, seed_x + d * dx, seed_y + d * dy)
        if s > best_line:
            best_line = s
            best_ang = ang

    def walk(start_x: float, start_y: float, init_ang: float) -> list[tuple[float, float]]:
        pts = []
        x, y, ang = start_x, start_y, init_ang
        visited = set()
        for _ in range(max_steps // 2):
            best_a = ang
            best_v = -1.0
            # Search within +/- 54 degrees so traced stroke stays smooth & W1-circuit-friendly
            for deg in (-54, -36, -20, -10, 0, 10, 20, 36, 54):
                a = ang + math.radians(deg)
                nx = x + step_px * math.cos(a)
                ny = y + step_px * math.sin(a)
                v = sample_bilinear(smooth_res, nx, ny)
                # Look 1 step further ahead to cross tiny hairline gaps without jumping away
                v2 = sample_bilinear(smooth_res, x + 1.8 * step_px * math.cos(a), y + 1.8 * step_px * math.sin(a))
                # Mild preference for straightness (sumi-e flow)
                val = (0.65 * v + 0.35 * v2) * (1.0 - 0.0022 * abs(deg))
                if val > best_v:
                    best_v = val
                    best_a = a
            if best_v < (0.09 if prefer_bold else 0.048):
                break
            nx = x + step_px * math.cos(best_a)
            ny = y + step_px * math.sin(best_a)
            cell = (int(nx // 2), int(ny // 2))
            if cell in visited:
                break
            visited.add(cell)
            pts.append((nx, ny))
            # Smooth heading update
            ang = best_a
            x, y = nx, ny
        return pts

    fwd = walk(float(seed_x), float(seed_y), best_ang)
    bwd = walk(float(seed_x), float(seed_y), best_ang + math.pi)
    path_px = list(reversed(bwd)) + [(float(seed_x), float(seed_y))] + fwd

    if len(path_px) < 2:
        # Short crisp mark (e.g. eye or nose detail)
        dx, dy = math.cos(best_ang) * 3.0, math.sin(best_ang) * 3.0
        path_px = [(seed_x - dx, seed_y - dy), (float(seed_x), float(seed_y)), (seed_x + dx, seed_y + dy)]

    arr_px = np.asarray(path_px, dtype=np.float32)
    # Convert to art [0..100] coordinates
    arr_uv = arr_px / float(W - 1) * 100.0
    diffs = np.diff(arr_uv, axis=0)
    seglens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(seglens.sum())
    if total_len < (4.0 if prefer_bold else 1.8):
        return None

    # Choose 3..6 control points proportional to stroke arc length
    n_ctrl = int(np.clip(round(total_len / 9.5) + 2, 3, 6))
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    s_new = np.linspace(0.0, total_len, n_ctrl)
    ctrl_u = np.interp(s_new, cum, arr_uv[:, 0])
    ctrl_v = np.interp(s_new, cum, arr_uv[:, 1])
    ctrl_pts = [[round(float(np.clip(u, 6.0, 94.0)), 2), round(float(np.clip(v, 6.0, 94.0)), 2)]
                for u, v in zip(ctrl_u, ctrl_v)]

    # Estimate natural brush weight & opacity along this ridge from the reference artwork
    xs_i = np.clip(np.round(arr_px[:, 0]).astype(int), 0, W - 1)
    ys_i = np.clip(np.round(arr_px[:, 1]).astype(int), 0, H - 1)
    local_thick = float(np.percentile(thickness_map[ys_i, xs_i], 70))
    local_dark = float(np.percentile(full_ref[ys_i, xs_i], 75))
    # Map grid pixels of half-width -> stroke weight (supports both thick sumi-e sweeps and fine lines)
    est_weight = float(np.clip(local_thick * 0.56, 0.22 if not prefer_bold else 0.45, 2.2))
    est_opacity = float(np.clip(0.55 + 0.45 * local_dark, 0.55, 0.98))

    return dict(
        name=f"s{idx:02d}",
        points=ctrl_pts,
        weight=round(est_weight, 3),
        opacity=round(est_opacity, 3),
        closed=False,
        category="body" if (prefer_bold or total_len > 16.0) else "detail",
    )


def stroke_loss(
    canvas: torch.Tensor,
    target: torch.Tensor,
    target_b2: torch.Tensor,
    target_b5: torch.Tensor,
    ctrl: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-scale structural + edge + negative-space sumi-e loss."""
    c4 = canvas[None, None]
    t4 = target[None, None]
    l_pix = F.l1_loss(c4, t4)
    l_b2 = F.l1_loss(gaussian_blur2d(c4, 2.0), target_b2)
    l_b5 = F.l1_loss(gaussian_blur2d(c4, 5.0), target_b5)

    # Penalize overpainting onto clean rice paper (preserves minimalist sumi-e restraint!)
    over = F.relu(canvas - target - 0.05)
    l_over = (over * over).mean()

    loss = 1.0 * l_pix + 0.85 * l_b2 + 0.55 * l_b5 + 1.8 * l_over

    # W1-circuit smoothness regularizer (keeps curves fluid & trackable on real analog wires)
    if ctrl is not None and ctrl.shape[0] >= 3:
        d2 = ctrl[2:] - 2.0 * ctrl[1:-1] + ctrl[:-2]
        l_curv = (d2 * d2).mean() / 100.0
        loss = loss + 0.004 * l_curv
    return loss


def optimize_single_stroke(
    base_canvas: torch.Tensor,
    target: torch.Tensor,
    target_b2: torch.Tensor,
    target_b5: torch.Tensor,
    stroke: dict,
    steps: int = 48,
    lr: float = 0.42,
) -> tuple[dict, torch.Tensor, float]:
    """Differentiable practice pass for one newly placed calligraphic stroke."""
    dev = target.device
    u_lin = torch.linspace(0.0, 100.0, GRID_N, device=dev)
    v_lin = torch.linspace(0.0, 100.0, GRID_N, device=dev)
    grid_v, grid_u = torch.meshgrid(v_lin, u_lin, indexing="ij")

    ctrl = torch.tensor(stroke["points"], dtype=torch.float32, device=dev, requires_grad=True)
    log_w = torch.tensor(math.log(max(0.18, float(stroke["weight"]))), dtype=torch.float32, device=dev, requires_grad=True)
    logit_op = torch.tensor(math.log(max(0.1, min(0.97, float(stroke["opacity"]))) / (1.0 - max(0.1, min(0.97, float(stroke["opacity"]))))),
                            dtype=torch.float32, device=dev, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [ctrl], "lr": lr},
        {"params": [log_w, logit_op], "lr": 0.06},
    ])

    best_loss = float("inf")
    best_state = None

    for _ in range(steps):
        opt.zero_grad()
        w = torch.exp(log_w).clamp(0.18, 2.5)
        op = torch.sigmoid(logit_op).clamp(0.45, 0.99)
        s_map = render_single_stroke_soft(ctrl.clamp(6.0, 94.0), w, op, grid_u, grid_v)
        comp = 1.0 - (1.0 - base_canvas) * (1.0 - s_map)
        loss = stroke_loss(comp, target, target_b2, target_b5, ctrl=ctrl)
        loss.backward()
        opt.step()
        with torch.no_grad():
            ctrl.clamp_(6.0, 94.0)
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_state = (ctrl.detach().clone(), float(w.detach().item()), float(op.detach().item()), comp.detach().clone())

    c_best, w_best, op_best, comp_best = best_state
    out = copy.deepcopy(stroke)
    out["points"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in c_best.cpu().numpy()]
    out["weight"] = round(w_best, 3)
    out["opacity"] = round(op_best, 3)
    return out, comp_best, best_loss


def global_joint_refine(
    strokes: list[dict],
    target: torch.Tensor,
    target_b2: torch.Tensor,
    target_b5: torch.Tensor,
    steps: int = 40,
) -> tuple[list[dict], torch.Tensor, float]:
    """Jointly harmonize all strokes together so junctions, balance, and weights cohere."""
    dev = target.device
    u_lin = torch.linspace(0.0, 100.0, GRID_N, device=dev)
    v_lin = torch.linspace(0.0, 100.0, GRID_N, device=dev)
    grid_v, grid_u = torch.meshgrid(v_lin, u_lin, indexing="ij")

    ctrls, log_ws, logit_ops = [], [], []
    for st in strokes:
        ctrls.append(torch.tensor(st["points"], dtype=torch.float32, device=dev, requires_grad=True))
        log_ws.append(torch.tensor(math.log(max(0.18, float(st["weight"]))), dtype=torch.float32, device=dev, requires_grad=True))
        p_op = max(0.1, min(0.97, float(st.get("opacity", 0.92))))
        logit_ops.append(torch.tensor(math.log(p_op / (1.0 - p_op)), dtype=torch.float32, device=dev, requires_grad=True))

    opt = torch.optim.Adam([
        {"params": ctrls, "lr": 0.16},
        {"params": log_ws + logit_ops, "lr": 0.035},
    ])

    best_loss = float("inf")
    best_snap = None

    for _ in range(steps):
        opt.zero_grad()
        canvas = torch.zeros((GRID_N, GRID_N), device=dev)
        curv_pen = torch.tensor(0.0, device=dev)
        for c, lw, lo in zip(ctrls, log_ws, logit_ops):
            w = torch.exp(lw).clamp(0.18, 2.5)
            op = torch.sigmoid(lo).clamp(0.45, 0.99)
            s_map = render_single_stroke_soft(c.clamp(6.0, 94.0), w, op, grid_u, grid_v)
            canvas = 1.0 - (1.0 - canvas) * (1.0 - s_map)
            if c.shape[0] >= 3:
                d2 = c[2:] - 2.0 * c[1:-1] + c[:-2]
                curv_pen = curv_pen + (d2 * d2).mean() / 100.0
        loss = stroke_loss(canvas, target, target_b2, target_b5) + 0.0015 * curv_pen / max(1, len(ctrls))
        loss.backward()
        opt.step()
        with torch.no_grad():
            for c in ctrls:
                c.clamp_(6.0, 94.0)
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_snap = (
                    [c.detach().cpu().numpy().copy() for c in ctrls],
                    [float(torch.exp(lw).clamp(0.18, 2.5).detach().item()) for lw in log_ws],
                    [float(torch.sigmoid(lo).clamp(0.45, 0.99).detach().item()) for lo in logit_ops],
                    canvas.detach().clone(),
                )

    c_list, w_list, op_list, best_canvas = best_snap
    refined = []
    for st, c_np, w, op in zip(strokes, c_list, w_list, op_list):
        d = copy.deepcopy(st)
        d["points"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in c_np]
        d["weight"] = round(w, 3)
        d["opacity"] = round(op, 3)
        refined.append(d)
    return refined, best_canvas, best_loss


# ---------------------------------------------------------------- structural metrics & preview rendering

def strokes_to_specs(strokes: list[dict]) -> list[StrokeSpec]:
    specs = []
    for d in strokes:
        arr = np.asarray(d["points"], dtype=float)
        span = float(np.hypot(*(arr.max(0) - arr.min(0))))
        specs.append(StrokeSpec(
            name=d["name"],
            points_uv=d["points"],
            weight=float(d.get("weight", 1.0)),
            closed=bool(d.get("closed", False)),
            opacity=float(d.get("opacity", 0.92)),
            category=d.get("category", "detail" if span < 16.0 else "body"),
        ))
    return specs


def render_clean_preview(strokes: list[dict], out_path: Path, size: int = 768,
                         title: str = "", subtitle: str = ""):
    """Render strokes using the exact calligraphic sumi-e renderer from stroke_hand.py."""
    specs = strokes_to_specs(strokes)
    drawn = []
    for sp in specs:
        cs = sp.to_circuit_stroke()
        uv = circuit_to_art(cs.points)
        # Simulated natural velocity (slightly slower at endpoints, flowing in mid-stroke)
        n = len(uv)
        t = np.linspace(0.0, math.pi, n)
        speeds = 24.0 + 28.0 * np.sin(t)
        drawn.append(dict(
            name=sp.name,
            category=sp.category,
            weight=sp.weight,
            opacity=sp.opacity,
            points_uv=uv.tolist(),
            speeds=speeds.tolist(),
        ))
    return render_ink_artwork(drawn, out_path, title=title, subtitle=subtitle, size=size)


def compute_structure_metrics(canvas: torch.Tensor, target: torch.Tensor) -> dict:
    """Compute honest pixel IoU, soft cosine similarity, and edge orientation cosine similarity."""
    c_bin = (canvas > 0.22).float()
    t_bin = (target > 0.22).float()
    inter = float((c_bin * t_bin).sum().item())
    union = float(((c_bin + t_bin) > 0).float().sum().item()) + 1e-6
    iou = inter / union

    # Blurred ink overlap cosine (tolerance for slight organic brushwork shift)
    cb = gaussian_blur2d(canvas[None, None], 2.0)
    tb = gaussian_blur2d(target[None, None], 2.0)
    ink_cos = float(F.cosine_similarity(cb.flatten(1), tb.flatten(1)).item())

    # Sobel edge cosine
    cgx, cgy = sobel_edges(cb)
    tgx, tgy = sobel_edges(tb)
    c_edge = torch.cat([cgx.flatten(1), cgy.flatten(1)], dim=1)
    t_edge = torch.cat([tgx.flatten(1), tgy.flatten(1)], dim=1)
    edge_cos = float(F.cosine_similarity(c_edge, t_edge).item())

    return dict(
        ink_iou=round(iou, 4),
        ink_cos=round(ink_cos, 4),
        edge_cos=round(edge_cos, 4),
    )


# ---------------------------------------------------------------- LFM3-Omni-2B Vision-Cortex Evaluator

class Lfm3VisionJudge:
    """Extracts LFM3-Omni-2B's internal ViT + multimodal projector visual embeddings for style alignment."""

    DISTRACTORS = ["cat", "dog", "bird", "fish", "horse", "flower", "tree", "house", "person", "scribble"]

    def __init__(self, lm, ref_img_path: Path):
        self.lm = lm
        self.ref_img_path = Path(ref_img_path)
        self.ref_feats = self.extract_features(self.ref_img_path)  # [N_patches, D] float32 unit-normed
        self.ref_global = F.normalize(self.ref_feats.mean(dim=0, keepdim=True), dim=-1)

        tok = lm.processor.tokenizer
        self.class_ids = []
        for c in self.DISTRACTORS:
            ids = list({tok.encode(v, add_special_tokens=False)[0] for v in (c, c.capitalize(), " " + c, " " + c.capitalize())})
            self.class_ids.append(ids)

    @torch.no_grad()
    def extract_features(self, img_path: Path) -> torch.Tensor:
        """Run ONLY LFM3's vision_tower + multi_modal_projector (~40 ms per image on 4080!)."""
        conv = [{"role": "user", "content": [
            {"type": "image", "image": str(img_path)},
            {"type": "text", "text": "."},
        ]}]
        inp = self.lm.processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.lm.device)
        feats = self.lm.model.get_image_features(
            pixel_values=inp["pixel_values"],
            image_grid_thw=inp["image_grid_thw"],
        )
        if isinstance(feats, (list, tuple)):
            feats = feats[0]
        feats = feats.float().reshape(-1, feats.shape[-1])
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def vision_similarity(self, img_path: Path) -> dict:
        """Compare candidate artwork to reference artwork inside LFM3's own vision cortex."""
        f = self.extract_features(img_path)
        g = F.normalize(f.mean(dim=0, keepdim=True), dim=-1)
        global_cos = float((g * self.ref_global).sum().item())
        if f.shape == self.ref_feats.shape:
            spatial_cos = float((f * self.ref_feats).sum(dim=-1).mean().item())
        else:
            spatial_cos = global_cos
        return dict(
            lfm3_global_cos=round(global_cos, 4),
            lfm3_spatial_cos=round(spatial_cos, 4),
        )

    @torch.no_grad()
    def blind_classify(self, img_path: Path, expected_subject: str | None = None) -> dict:
        """Caption-free blind recognition + 10-way logit distribution."""
        prompt = (
            "What does this minimalist black ink drawing depict? "
            f"Choose the single best word from: {', '.join(self.DISTRACTORS)}. Answer with one word only."
        )
        conv = [{"role": "user", "content": [
            {"type": "image", "image": str(img_path)},
            {"type": "text", "text": prompt},
        ]}]
        inp = self.lm.processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.lm.device)
        logits = self.lm.model(**inp, logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(logits, dim=-1)
        scores = torch.stack([torch.logsumexp(lp[ids], dim=0) for ids in self.class_ids])
        probs = torch.softmax(scores, dim=0)
        top_idx = int(torch.argmax(probs).item())

        rep = self.lm.generate([{"role": "user", "content": [
            {"type": "image", "image": str(img_path)},
            {"type": "text", "text": "What animal or object does this ink drawing depict? Answer in 2-5 words."},
        ]}], mode="text", max_new_tokens=16)

        res = dict(
            blind_caption=rep.text.strip(),
            top_class=self.DISTRACTORS[top_idx],
            top_prob=round(float(probs[top_idx].item()), 4),
        )
        if expected_subject and expected_subject.lower() in self.DISTRACTORS:
            si = self.DISTRACTORS.index(expected_subject.lower())
            other_mask = [j for j in range(len(self.DISTRACTORS)) if j != si]
            margin = float(scores[si].item() - torch.logsumexp(scores[other_mask], dim=0).item())
            res["subject_margin"] = round(margin, 4)
            res["subject_prob"] = round(float(probs[si].item()), 4)
        return res

    @torch.no_grad()
    def title_and_critique(self, img_path: Path) -> tuple[str, str]:
        """Ask LFM3 to title and briefly critique the practiced sumi-e piece."""
        rep = self.lm.generate([{"role": "user", "content": [
            {"type": "image", "image": str(img_path)},
            {"type": "text", "text": (
                "You painted this minimalist Japanese sumi-e ink artwork through a real analog circuit. "
                "Reply with two short lines:\n"
                "TITLE: <poetic 3-6 word title>\n"
                "NOTE: <one honest sentence critiquing the brushwork and likeness>"
            )},
        ]}], mode="text", max_new_tokens=80)
        txt = rep.text.strip()
        title, note = "Sumi-e Study Through the Wire", txt
        for line in txt.splitlines():
            u = line.strip()
            if u.upper().startswith("TITLE:"):
                title = u.split(":", 1)[1].strip().strip('"').strip("'")
            elif u.upper().startswith("NOTE:"):
                note = u.split(":", 1)[1].strip()
        return title, note


# ---------------------------------------------------------------- visual progression & triptych strips

def save_strip(panels: list[tuple[str, Path]], out_path: Path, panel_sz: int = 512):
    """Compose a clean gallery comparison strip with crisp labels."""
    n = len(panels)
    hdr = 42
    gap = 12
    W = n * panel_sz + (n + 1) * gap
    H = panel_sz + hdr + gap * 2
    sheet = Image.new("RGB", (W, H), (242, 237, 228))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("georgia.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for i, (label, path) in enumerate(panels):
        im = Image.open(path).convert("RGB").resize((panel_sz, panel_sz), Image.Resampling.LANCZOS)
        x = gap + i * (panel_sz + gap)
        sheet.paste(im, (x, hdr))
        draw.text((x + 6, 11), label, fill=(45, 38, 34), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


# ---------------------------------------------------------------- practice workflow

def run_practice(
    ref_path: Path,
    max_strokes: int = 26,
    polish_steps: int = 24,
    subject: str | None = "cat",
    resume: bool = False,
    use_lfm3: bool = True,
    seed: int = 7,
):
    slug = slugify(ref_path.stem)
    sdir = STYLE_DIR / slug
    sdir.mkdir(parents=True, exist_ok=True)
    state_path = sdir / "practice_state.json"

    t0 = time.perf_counter()
    print(f"[style_artist] Analyzing reference artwork: {ref_path}")
    ink_grid, profile, ref_norm_path = analyze_reference(ref_path, sdir)
    print(
        f"  style profile: coverage={profile['ink_coverage']*100:.1f}%, "
        f"thickness p50={profile['thickness_p50_px']}px / p90={profile['thickness_p90_px']}px, "
        f"paper_rgb={profile['paper_rgb']}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = torch.from_numpy(ink_grid).to(device)
    target_b2 = gaussian_blur2d(target[None, None], 2.0)
    target_b5 = gaussian_blur2d(target[None, None], 5.0)
    thickness_map = _compute_thickness_map(ink_grid)
    rng = np.random.default_rng(seed)

    # Load or initialize practice state
    if resume and state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        strokes = st["strokes"]
        milestones = st.get("milestones", [])
        print(f"[style_artist] Resuming from {len(strokes)} practiced strokes.")
    else:
        strokes = []
        milestones = []

    lm = judge = None
    if use_lfm3:
        from lfm3_core import Lfm3
        print("[style_artist] Loading LFM3-Omni-2B Vision Cortex on GPU...")
        lm = Lfm3().load()
        lm.model.requires_grad_(False)
        judge = Lfm3VisionJudge(lm, ref_norm_path)

    # Render current canvas
    canvas = render_strokes_soft(strokes, device) if strokes else torch.zeros_like(target)
    cur_loss = float(stroke_loss(canvas, target, target_b2, target_b5).item())

    # Milestone 0: Blank canvas baseline
    if not milestones:
        blank_p = sdir / "stage_00_blank.png"
        render_clean_preview([], blank_p, size=768)
        m0 = dict(stage="00_blank", n_strokes=0, loss=round(cur_loss, 5), **compute_structure_metrics(canvas, target))
        if judge:
            m0.update(judge.vision_similarity(blank_p))
            m0.update(judge.blind_classify(blank_p, expected_subject=subject))
        milestones.append(m0)
        print(f"  [stage 00 blank] loss={cur_loss:.4f} | lfm3_spatial={m0.get('lfm3_spatial_cos', 'n/a')} | blind={m0.get('blind_caption', 'n/a')}")

    # Progressive stroke-by-stroke painting from blank canvas
    n_bold = max(6, max_strokes // 4)
    milestone_counts = {max(6, max_strokes // 4), max(14, max_strokes // 2), max_strokes}

    print(f"[style_artist] Practicing stroke-by-stroke up to {max_strokes} calligraphic strokes (device={device})...")
    attempts = 0
    consecutive_rejects = 0
    while len(strokes) < max_strokes and attempts < max_strokes * 4:
        attempts += 1
        k = len(strokes)
        prefer_bold = k < n_bold
        residual = np.clip(ink_grid - canvas.detach().cpu().numpy(), 0.0, 1.0)
        if float(residual.max()) < 0.09:
            print(f"  residual ink exhausted at stroke {k} (max={residual.max():.3f}) -> stopping early.")
            break

        # Propose 4 candidate ridge strokes (diverse residual seeds) and keep the best refinement
        best_cand = None
        for trial in range(4):
            prop = propose_ridge_stroke(
                residual, ink_grid, thickness_map,
                prefer_bold=prefer_bold,
                idx=k,
                rng=rng,
                max_len_uv=58.0 if prefer_bold else 30.0,
            )
            if prop is None:
                continue
            opt_st, comp, lv = optimize_single_stroke(
                canvas, target, target_b2, target_b5, prop,
                steps=42 if trial == 0 else 28,
                lr=0.38 if prefer_bold else 0.28,
            )
            if best_cand is None or lv < best_cand[2]:
                best_cand = (opt_st, comp, lv)

        if best_cand is None:
            if prefer_bold:
                n_bold = k
                continue
            break
        opt_st, comp, lv = best_cand
        # Verify stroke actually helps (threshold scaled for delicate fine sumi-e details like eyes/whiskers!)
        min_gain = 0.00010 if prefer_bold else 0.000015
        if lv >= cur_loss - min_gain:
            if prefer_bold:
                n_bold = k
                consecutive_rejects = 0
                continue
            consecutive_rejects += 1
            if consecutive_rejects >= 5:
                print(f"  converged cleanly at {len(strokes)} strokes (no further loss reduction).")
                break
            continue
        consecutive_rejects = 0

        strokes.append(opt_st)
        canvas = comp
        cur_loss = lv
        sm = compute_structure_metrics(canvas, target)
        print(
            f"  stroke {len(strokes):02d}/{max_strokes} ({opt_st['category']:6s}, w={opt_st['weight']:.2f}, pts={len(opt_st['points'])}) "
            f"loss={cur_loss:.4f} | iou={sm['ink_iou']:.3f} | ink_cos={sm['ink_cos']:.3f} | edge_cos={sm['edge_cos']:.3f}",
            flush=True,
        )

        if len(strokes) in milestone_counts:
            st_name = f"stage_{len(strokes):02d}_strokes"
            p_img = sdir / f"{st_name}.png"
            render_clean_preview(strokes, p_img, size=768)
            m = dict(stage=st_name, n_strokes=len(strokes), loss=round(cur_loss, 5), **sm)
            if judge:
                m.update(judge.vision_similarity(p_img))
                m.update(judge.blind_classify(p_img, expected_subject=subject))
            milestones.append(m)
            print(
                f"  >>> milestone {st_name}: lfm3_spatial={m.get('lfm3_spatial_cos', 'n/a')} "
                f"| lfm3_global={m.get('lfm3_global_cos', 'n/a')} | blind='{m.get('blind_caption', 'n/a')}'"
            )

        # Atomic checkpoint every 4 strokes
        if len(strokes) % 4 == 0:
            save_json_atomic(state_path, dict(
                slug=slug, ref_path=str(ref_path), ref_norm_path=str(ref_norm_path),
                style_profile=profile, strokes=strokes, milestones=milestones,
                loss=round(cur_loss, 5),
            ))

    # Global joint harmonization across all strokes together
    print("[style_artist] Running global joint brushwork harmonization...")
    strokes, canvas, cur_loss = global_joint_refine(strokes, target, target_b2, target_b5, steps=45)
    sm_joint = compute_structure_metrics(canvas, target)
    joint_p = sdir / "stage_joint_harmonized.png"
    render_clean_preview(strokes, joint_p, size=768)
    m_joint = dict(stage="joint_harmonized", n_strokes=len(strokes), loss=round(cur_loss, 5), **sm_joint)
    if judge:
        m_joint.update(judge.vision_similarity(joint_p))
        m_joint.update(judge.blind_classify(joint_p, expected_subject=subject))
    milestones.append(m_joint)
    print(
        f"  [joint] loss={cur_loss:.4f} | iou={sm_joint['ink_iou']:.3f} | edge_cos={sm_joint['edge_cos']:.3f} "
        f"| lfm3_spatial={m_joint.get('lfm3_spatial_cos', 'n/a')} | blind='{m_joint.get('blind_caption', 'n/a')}'"
    )

    # LFM3 Vision-Cortex Perceptual Style Polish (optimizes brushwork directly in LFM3's visual feature space!)
    polish_accepted = 0
    if judge and polish_steps > 0 and strokes:
        print(f"[style_artist] Running LFM3 Vision-Cortex style polish ({polish_steps} proposals)...")
        tmp_p = sdir / "_polish.png"
        best_vis = judge.vision_similarity(joint_p)
        best_struct = sm_joint
        best_obj = 0.55 * best_vis["lfm3_spatial_cos"] + 0.25 * best_vis["lfm3_global_cos"] + 0.20 * best_struct["edge_cos"]

        for step in range(1, polish_steps + 1):
            cand = copy.deepcopy(strokes)
            # Perturb 1-2 strokes gently (brush weight, opacity, or slight artistic curve adjustment)
            for _ in range(1 if rng.random() < 0.7 else 2):
                s = cand[int(rng.integers(len(cand)))]
                op = rng.choice(["weight", "weight", "opacity", "nudge_pt"])
                if op == "weight":
                    s["weight"] = round(float(np.clip(s["weight"] * rng.uniform(0.82, 1.22), 0.30, 2.4)), 3)
                elif op == "opacity":
                    s["opacity"] = round(float(np.clip(s["opacity"] + rng.normal(0, 0.08), 0.48, 0.99)), 3)
                else:
                    j = int(rng.integers(len(s["points"])))
                    s["points"][j][0] = round(float(np.clip(s["points"][j][0] + rng.normal(0, 0.9), 6.0, 94.0)), 2)
                    s["points"][j][1] = round(float(np.clip(s["points"][j][1] + rng.normal(0, 0.9), 6.0, 94.0)), 2)

            render_clean_preview(cand, tmp_p, size=768)
            vis = judge.vision_similarity(tmp_p)
            c_t = render_strokes_soft(cand, device)
            st_m = compute_structure_metrics(c_t, target)
            obj = 0.55 * vis["lfm3_spatial_cos"] + 0.25 * vis["lfm3_global_cos"] + 0.20 * st_m["edge_cos"]
            if obj > best_obj + 0.0005:
                strokes = cand
                canvas = c_t
                best_vis = vis
                best_struct = st_m
                best_obj = obj
                polish_accepted += 1
                print(
                    f"  polish {step:02d}/{polish_steps} ACCEPTED -> obj={best_obj:.4f} "
                    f"(lfm3_spatial={vis['lfm3_spatial_cos']:.4f}, global={vis['lfm3_global_cos']:.4f}, edge={st_m['edge_cos']:.4f})",
                    flush=True,
                )
        if tmp_p.exists():
            tmp_p.unlink()

    # Final practiced render + LFM3 title & critique
    final_preview = sdir / "practiced_preview.png"
    final_clean = sdir / "practiced_clean.png"
    render_clean_preview(strokes, final_clean, size=768)

    title, note = "Sumi-e Study Through the Wire", "Practiced stroke-by-stroke from reference."
    final_m = dict(stage="final_practiced", n_strokes=len(strokes), polish_accepted=polish_accepted,
                   **compute_structure_metrics(canvas, target))
    if judge:
        final_m.update(judge.vision_similarity(final_clean))
        final_m.update(judge.blind_classify(final_clean, expected_subject=subject))
        title, note = judge.title_and_critique(final_clean)
    milestones.append(final_m)

    render_clean_preview(
        strokes, final_preview, size=1024,
        title=f"\"{title}\" (Practiced Plan)",
        subtitle=f"{len(strokes)} strokes | LFM3 vision spatial cos {final_m.get('lfm3_spatial_cos', 0):.3f} | zero hardcoded templates",
    )

    # Build visual progression strip
    strip_panels = [("Reference Artwork", ref_norm_path)]
    for m in milestones:
        st = m["stage"]
        if st.startswith("stage_") and st != "stage_00_blank":
            p = sdir / f"{st}.png"
            if p.exists():
                strip_panels.append((f"{m['n_strokes']} Strokes (cos {m.get('lfm3_spatial_cos', 0):.2f})", p))
    strip_panels.append((f"Final Practiced ({len(strokes)} strokes)", final_clean))
    prog_path = save_strip(strip_panels, sdir / "practice_progression.png", panel_sz=480)

    elapsed = round(time.perf_counter() - t0, 1)
    state_out = dict(
        slug=slug,
        ref_path=str(ref_path),
        ref_norm_path=str(ref_norm_path),
        style_profile=profile,
        strokes=strokes,
        milestones=milestones,
        title=title,
        critique=note,
        polish_accepted=polish_accepted,
        elapsed_s=elapsed,
        practiced_preview=str(final_preview),
        practice_progression=str(prog_path),
    )
    save_json_atomic(state_path, state_out)
    print("\n=== PRACTICE COMPLETE ===")
    print(f"  Title:        {title}")
    print(f"  Critique:     {note}")
    print(f"  Strokes:      {len(strokes)} | Elapsed: {elapsed}s")
    print(f"  Final metrics: {json.dumps(final_m)}")
    print(f"  Progression:  {prog_path}")
    return state_out


# ---------------------------------------------------------------- real ULX3S board execution

def order_strokes_for_hardware(strokes: list[dict]) -> list[dict]:
    """Order strokes naturally (bold gesture -> medium -> fine) with nearest-neighbor pen-up travel."""
    bold = [s for s in strokes if float(s.get("weight", 1.0)) >= 0.95]
    med = [s for s in strokes if 0.55 <= float(s.get("weight", 1.0)) < 0.95]
    fine = [s for s in strokes if float(s.get("weight", 1.0)) < 0.55]

    ordered = []
    cur = np.array([50.0, 50.0])
    for group in (bold, med, fine):
        rem = list(group)
        while rem:
            # Pick stroke whose start OR end is closest to current pen position (reversing stroke if end is closer!)
            best_i = 0
            best_d = 1e9
            best_rev = False
            for i, s in enumerate(rem):
                p0 = np.array(s["points"][0])
                p1 = np.array(s["points"][-1])
                d0 = float(np.hypot(*(p0 - cur)))
                d1 = float(np.hypot(*(p1 - cur)))
                if d0 < best_d:
                    best_d, best_i, best_rev = d0, i, False
                if d1 < best_d:
                    best_d, best_i, best_rev = d1, i, True
            chosen = copy.deepcopy(rem.pop(best_i))
            if best_rev:
                chosen["points"] = list(reversed(chosen["points"]))
            # Physical W1 circuit guard: ensure delicate marks (e.g. almond eyes) span >= 4.2 art units (~25 px)
            # so AdaptiveStrokeHand's arrival tolerance doesn't skip them before the brush touches down.
            arr = np.asarray(chosen["points"], dtype=float)
            diffs = np.diff(arr, axis=0)
            arc_len = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum()) if len(diffs) else 0.0
            if 0.01 < arc_len < 4.2:
                ctr = arr.mean(axis=0)
                scale = 4.2 / arc_len
                arr = np.clip(ctr + (arr - ctr) * scale, 6.0, 94.0)
                chosen["points"] = [[round(float(u), 2), round(float(v), 2)] for u, v in arr]
            ordered.append(chosen)
            cur = np.array(chosen["points"][-1])
    return ordered


def run_real_board(slug: str, port: str = "COM5", sim: bool = False, subject: str | None = "cat", use_lfm3: bool = True):
    sdir = STYLE_DIR / slug
    state_path = sdir / "practice_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"No practice_state.json found in {sdir}. Run `practice` first.")

    st = json.loads(state_path.read_text(encoding="utf-8"))
    ref_norm_path = Path(st["ref_norm_path"])
    strokes = order_strokes_for_hardware(st["strokes"])
    specs = strokes_to_specs(strokes)

    fw_path = sdir / ("hand_fast_weights_sim.json" if sim else "hand_fast_weights_real.json")
    step_model = AdaptiveStepModel.load(fw_path) if fw_path.exists() else AdaptiveStepModel()

    mode_str = "SIMULATION" if sim else f"REAL ULX3S ({port})"
    print(f"[style_artist] Executing {len(specs)} practiced strokes on {mode_str} (online fast weights)...")
    t0 = time.perf_counter()
    res = run_strokes(
        specs,
        sim=sim,
        port=port,
        step_model=step_model,
        time_limit=600.0,
    )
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
    clean_out = sdir / f"style_{tag}_clean.png"
    final_out = sdir / f"style_{tag}_final.png"
    diag_out = sdir / f"style_{tag}_diagnostic.png"
    triptych_out = sdir / f"style_{tag}_triptych.png"

    render_ink_artwork(res["drawn_strokes"], clean_out, size=768)

    vis_metrics = {}
    blind_res = {}
    title = st.get("title", "Sumi-e Study Through the Wire")
    critique = st.get("critique", "")
    if use_lfm3:
        from lfm3_core import Lfm3
        print("[style_artist] Evaluating physical board artwork with LFM3-Omni-2B Vision Cortex...")
        lm = Lfm3().load()
        lm.model.requires_grad_(False)
        judge = Lfm3VisionJudge(lm, ref_norm_path)
        vis_metrics = judge.vision_similarity(clean_out)
        blind_res = judge.blind_classify(clean_out, expected_subject=subject)
        title, critique = judge.title_and_critique(clean_out)
        print(
            f"  LFM3 on real board: spatial_cos={vis_metrics['lfm3_spatial_cos']:.4f} "
            f"| global_cos={vis_metrics['lfm3_global_cos']:.4f} "
            f"| blind='{blind_res['blind_caption']}' ({blind_res['top_class']} {blind_res['top_prob']*100:.1f}%)"
        )

    sub = (
        f"{'Sim' if sim else 'Live ULX3S ' + port} | {len(specs)} strokes | {elapsed}s | "
        f"{res['frames_per_s']} fps | {res['adaptive_updates']} online updates | mean err {avg_err} px"
    )
    render_ink_artwork(res["drawn_strokes"], final_out, title=f"\"{title}\"", subtitle=sub, size=1200)
    render_ink_artwork(
        res["drawn_strokes"], diag_out,
        title=f"Diagnostic: {title}", subtitle=sub,
        size=1200, grid=True, planned_specs=specs, show_planned=True,
    )

    # 3-panel gallery comparison: Reference | Practiced Plan | Live ULX3S Physical Drawing
    prac_clean = sdir / "practiced_clean.png"
    panels = [("1. Reference Artwork", ref_norm_path)]
    if prac_clean.exists():
        panels.append(("2. Practiced Brush Plan (0 Templates)", prac_clean))
    panels.append((f"3. {'Sim' if sim else 'Live ULX3S'} Circuit Ink ({avg_err} px err)", clean_out))
    save_strip(panels, triptych_out, panel_sz=512)

    session = dict(
        slug=slug,
        sim=sim,
        port=port,
        elapsed_s=elapsed,
        finished=res["finished"],
        problem=res["problem"],
        frames_per_s=res["frames_per_s"],
        worst_lag_ms=res["worst_lag_ms"],
        resting_duty_pct=res["resting_duty_pct"],
        resting_rate_hz=res["resting_rate_hz"],
        total_commands=res["total_commands"],
        adaptive_updates=res["adaptive_updates"],
        mean_err_px=avg_err,
        stroke_results=res["stroke_results"],
        vision_metrics=vis_metrics,
        blind_recognition=blind_res,
        title=title,
        critique=critique,
        outputs=dict(
            final=str(final_out),
            diagnostic=str(diag_out),
            triptych=str(triptych_out),
            fast_weights=str(fw_path),
        ),
    )
    save_json_atomic(sdir / f"{tag}_session.json", session)
    print(f"\n=== {mode_str} ARTWORK COMPLETE ===")
    print(f"  Title:    {title}")
    print(f"  Critique: {critique}")
    print(f"  Final:    {final_out}")
    print(f"  Triptych: {triptych_out}")
    return session


def main():
    ap = argparse.ArgumentParser(description="Reference-Guided Practicing Sumi-e Painter (LFM3 + ULX3S)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("practice", help="Practice painting a reference artwork stroke-by-stroke from a blank canvas")
    p1.add_argument("--ref", type=Path, required=True, help="Path to reference artwork image")
    p1.add_argument("--strokes", type=int, default=26, help="Maximum strokes to practice")
    p1.add_argument("--polish", type=int, default=24, help="LFM3 Vision-Cortex style polish steps")
    p1.add_argument("--subject", type=str, default="cat", help="Optional expected subject for 10-way logit tracking")
    p1.add_argument("--resume", action="store_true", help="Resume from saved practice_state.json")
    p1.add_argument("--no-lfm3", action="store_true", help="Skip LFM3 vision scoring (fast structural debug)")
    p1.add_argument("--seed", type=int, default=7)

    p2 = sub.add_parser("real", help="Execute practiced strokes live on real ULX3S hardware (or --sim)")
    p2.add_argument("--slug", type=str, required=True, help="Slug under style_state/ (e.g. ref_sumie_cat)")
    p2.add_argument("--port", type=str, default="COM5")
    p2.add_argument("--sim", action="store_true", help="Dry-run in circuit simulation before real board")
    p2.add_argument("--subject", type=str, default="cat")
    p2.add_argument("--no-lfm3", action="store_true")

    args = ap.parse_args()
    if args.cmd == "practice":
        run_practice(
            args.ref, max_strokes=args.strokes, polish_steps=args.polish,
            subject=args.subject, resume=args.resume, use_lfm3=not args.no_lfm3, seed=args.seed,
        )
    elif args.cmd == "real":
        run_real_board(args.slug, port=args.port, sim=args.sim, subject=args.subject, use_lfm3=not args.no_lfm3)


if __name__ == "__main__":
    main()
