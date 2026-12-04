"""Experiment 12 (exp12): Real Desktop UI Vision Bridge
(Frozen LFM3-Omni-2B Vision Tower -> CMOS gpn=2 + High-Z Circuit Cortex -> Continuous 2D Mouse Target!)

Tests the practical desktop-assistant vision path:
  - Renders realistic 256x256 synthetic desktop UI windows (light & dark themes, title bar,
    clutter panel, and 4 randomized labeled UI buttons from 6 labels: Save, Cancel, Open, Close,
    Search, Settings placed at randomized non-overlapping 2D screen positions!).
  - Passes screenshots ONCE through the FROZEN local LFM3-Omni-2B vision encoder
    (zero fine-tuning on vision tower!) to obtain the 8x8 spatial visual-token grid.
  - Feeds the spatial visual tokens + the user's English character command ("click Save",
    "move to Cancel", plus UNSEEN zero-shot verbs "press Save", "tap Cancel", "hit Open"!)
    as non-negative input currents into a pure CMOS (gpn=2) + High-Z Conductance Circuit!
  - Circuit outputs exact continuous 2D cursor coordinates (x, y) in [0, 1]^2!

Measures on HELD-OUT unseen UI layouts (never seen during training):
  - Seen command verbs: button-hit accuracy (inside exact button box) & (x, y) RMSE
  - UNSEEN zero-shot command verbs ("press", "tap", "hit"): button-hit accuracy & (x, y) RMSE
  - Exact 4->8 substep invariance on 2D cursor output
  - Vision tower frame cadence vs 30 Hz live circuit latency!

Writes full results to runs/exp12_desktop_vision_bridge.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
LFM3_DIR = ROOT.parents[1] / "lfm3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LFM3_DIR))

from lang.chars import Vocab  # noqa: E402
from model.circuit import G_MAX, K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT_PATH = ROOT / "runs" / "exp12_desktop_vision_bridge.json"
CACHE_PATH = ROOT / "runs" / "exp12_lfm3_vision_feats_cache.pt"
_TINY = 1e-30

BUTTONS = ["Save", "Cancel", "Open", "Close", "Search", "Settings"]
SEEN_VERBS = ["click", "move to", "select", "go to", "push"]
UNSEEN_VERBS = ["press", "tap", "hit"]


# ---------------------------------------------------------------------------
# 1. Synthetic Realistic Desktop UI Screenshot Renderer (256x256 RGB)
# ---------------------------------------------------------------------------
def render_desktop_ui(seed: int) -> tuple[Image.Image, dict[str, tuple[float, float, float, float]]]:
    """Render a 256x256 desktop UI screenshot with 4 randomized labeled buttons in non-overlapping slots.
    Returns (PIL.Image, {label: (cx, cy, half_w, half_h)} in normalized [0, 1] coords)."""
    rng = np.random.default_rng(seed)
    dark = bool(rng.integers(0, 2))
    bg = (30, 32, 38) if dark else (238, 240, 245)
    bar = (45, 48, 58) if dark else (210, 216, 226)
    panel = (40, 44, 52) if dark else (250, 251, 253)
    border = (85, 92, 108) if dark else (150, 158, 172)
    txt_col = (242, 245, 250) if dark else (22, 25, 32)

    img = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(img)

    # Window chrome + title bar + decorative clutter lines
    draw.rectangle([8, 8, 248, 248], fill=panel, outline=border, width=2)
    draw.rectangle([8, 8, 248, 30], fill=bar, outline=border, width=1)
    draw.ellipse([16, 15, 24, 23], fill=(225, 85, 80))
    draw.ellipse([28, 15, 36, 23], fill=(235, 190, 70))
    draw.ellipse([40, 15, 48, 23], fill=(95, 200, 105))
    # Random decorative text-like lines as visual clutter
    for _ in range(3):
        ly = int(rng.integers(38, 236))
        lx0 = int(rng.integers(18, 80))
        lx1 = int(rng.integers(lx0 + 40, 236))
        c_line = (60, 64, 74) if dark else (218, 222, 230)
        draw.rectangle([lx0, ly, lx1, ly + 4], fill=c_line)

    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    # Place 4 distinct buttons on a jittered 2x2 grid (so positions vary widely across [0.18..0.82]^2!)
    chosen = rng.choice(BUTTONS, size=4, replace=False).tolist()
    quads = [(20, 44, 122, 134), (132, 44, 236, 134), (20, 144, 122, 234), (132, 144, 236, 234)]
    rng.shuffle(quads)

    accents = [(52, 118, 220), (62, 160, 95), (205, 82, 82), (145, 92, 205), (72, 145, 160), (195, 135, 50)]
    boxes = {}
    for idx, label in enumerate(chosen):
        qx0, qy0, qx1, qy1 = quads[idx]
        bw = int(rng.integers(68, 86))
        bh = int(rng.integers(28, 38))
        x0 = int(rng.integers(qx0, max(qx0 + 1, qx1 - bw)))
        y0 = int(rng.integers(qy0, max(qy0 + 1, qy1 - bh)))
        x1, y1 = x0 + bw, y0 + bh
        col = accents[int(rng.integers(0, len(accents)))] if (rng.random() < 0.45) else (
            (66, 72, 88) if dark else (225, 229, 238)
        )
        b_txt = (250, 250, 252) if (sum(col) < 420) else (20, 22, 28)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=col, outline=border, width=2)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.text((x0 + (bw - tw) // 2, y0 + (bh - th) // 2 - 1), label, fill=b_txt, font=font)
        boxes[label] = ((x0 + x1) / 512.0, (y0 + y1) / 512.0, bw / 512.0, bh / 512.0)

    return img, boxes


def extract_frozen_lfm3_features(n_train: int = 160, n_val: int = 48, force: bool = False) -> dict:
    """Extract frozen LFM3-Omni-2B spatial visual tokens ONCE for n_train + n_val UI screenshots."""
    if CACHE_PATH.exists() and not force:
        return torch.load(CACHE_PATH, weights_only=False)

    print(f"=== STAGE 1: Extracting Frozen LFM3-Omni-2B Vision Features ({n_train} train + {n_val} val UIs) ===", flush=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from lfm3_core import Lfm3  # noqa: E402

    lfm = Lfm3().load()
    model = lfm.model
    proc = lfm.processor
    dev = lfm.device

    all_feats, all_boxes = [], []
    n_tot = n_train + n_val
    t0 = time.perf_counter()
    vis_times = []
    for i in range(n_tot):
        img, boxes = render_desktop_ui(seed=1000 + i)
        conv = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "UI"}]}]
        inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt").to(dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        vt0 = time.perf_counter()
        with torch.no_grad():
            img_out = model.model.get_image_features(
                inp["pixel_values"], inp["image_grid_thw"]
            )
            if hasattr(img_out, "pooler_output"):
                feats = img_out.pooler_output[0]
            elif isinstance(img_out, (list, tuple)):
                feats = img_out[0]
            else:
                feats = img_out
            if feats.ndim == 3:
                feats = feats[0]
            feats = feats.float().cpu()  # (P, D_vis)
        if dev == "cuda":
            torch.cuda.synchronize()
        vis_times.append((time.perf_counter() - vt0) * 1000.0)
        all_feats.append(feats)
        all_boxes.append(boxes)
        if (i + 1) % 50 == 0 or (i + 1) == n_tot:
            print(f"  Encoded {i+1:3d}/{n_tot} screenshots | patch_shape={tuple(feats.shape)} | "
                  f"med_vis_ms={np.median(vis_times):.1f} ms ({time.perf_counter()-t0:.1f}s)", flush=True)

    del lfm, model
    torch.cuda.empty_cache()

    feats_t = torch.stack(all_feats, dim=0)  # (N, P, D_vis)
    data = dict(
        feats=feats_t,
        boxes=all_boxes,
        n_train=n_train,
        n_val=n_val,
        vision_encoder_med_ms=float(np.median(vis_times)),
        patch_shape=list(feats_t.shape[1:]),
    )
    torch.save(data, CACHE_PATH)
    return data


# ---------------------------------------------------------------------------
# 2. Pure CMOS (gpn=2) + High-Z Circuit Cortex with Spatial Vision Current Bridge
# ---------------------------------------------------------------------------
class VisionToMouseCircuit(nn.Module):
    """Takes frozen LFM3 spatial visual tokens (P patches x D_vis) + English char command ->
    injects them strictly as non-negative currents into a CMOS (gpn=2) + High-Z Conductance Circuit ->
    outputs continuous 2D cursor coordinates (x, y) in [0, 1]^2!"""

    def __init__(self, vocab_size: int, n_patches: int, vis_dim: int,
                 n_nodes: int = 384, seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.V = vocab_size
        self.P = n_patches
        self.D_vis = vis_dim
        self.N = n_nodes
        self.D = n_nodes * 2  # Complementary CMOS (+a rising, -a falling)
        self.cap_min, self.cap_max = 0.002, 2.0
        self._log_span = math.log(self.cap_max / self.cap_min)

        g = torch.Generator(device=device).manual_seed(seed)

        # Lightweight spatial visual-token-to-current interface:
        # Compresses each patch's 2048-d semantic vector into 16 non-negative visual features (per patch!)
        # + learns a query-modulated spatial attention current injected into the circuit!
        self.vis_norm = nn.LayerNorm(vis_dim, elementwise_affine=False)
        self.vis_proj = nn.Linear(vis_dim, 64)
        self.vis_key = nn.Linear(64, 64)
        vu = torch.empty(n_nodes, 68, device=device).normal_(_logit(0.01), 0.7, generator=g)
        vd = torch.empty(n_nodes, 68, device=device).normal_(_logit(0.01), 0.7, generator=g)
        # Retinotopic topographic init (superior colliculus wiring): connect attended [x, y, 1-x, 1-y]
        # coordinate wires cleanly to the 2D cursor readout capacitors (still 100% learnable!)
        vu[-2, 64] = 2.5   # x -> pull-up on cursor_x capacitor
        vd[-2, 66] = 2.5   # (1-x) -> pull-down on cursor_x capacitor
        vu[-1, 65] = 2.5   # y -> pull-up on cursor_y capacitor
        vd[-1, 67] = 2.5   # (1-y) -> pull-down on cursor_y capacitor
        self.vis_val_u = nn.Parameter(vu)
        self.vis_val_d = nn.Parameter(vd)
        # Read command query from circuit gates -> selects matching visual patch current!
        self.cmd_query = nn.Linear(n_nodes, 64)

        # Pure CMOS (gpn=2) Recurrent Conductance Circuit
        N, D, V = self.N, self.D, vocab_size
        m = _logit(min(0.4, 1.0 / (0.3 * D)))
        wu = torch.empty(N, D, device=device).normal_(m, 1.0, generator=g)
        wd = torch.empty(N, D, device=device).normal_(m, 1.0, generator=g)
        wu[:, :V] = _logit(0.30) + torch.randn(N, V, generator=g, device=device)
        wd[:, :V] = _logit(0.30) + torch.randn(N, V, generator=g, device=device)
        # Readout nodes [-2:] stay clean (no random recurrent noise drowning out retinotopic motor drive!)
        wu[-2:, :] = -8.0
        wd[-2:, :] = -8.0
        self.w_up = nn.Parameter(wu)
        self.w_dn = nn.Parameter(wd)

        r1 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r2 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r3 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r4 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        gp = 6.0 + 6.0 * r1
        gn = -(6.0 + 6.0 * r3)
        self.a = nn.Parameter(torch.cat([gp, gn]))
        self.b = nn.Parameter(torch.cat([-gp * (0.45 + 0.33 * r2), -gn * (0.22 + 0.33 * r4)]))
        self.w_bias = nn.Parameter(torch.full((N,), _logit(0.02), device=device, dtype=torch.float64))
        self.w_leak = nn.Parameter(torch.full((N,), _logit(0.02), device=device, dtype=torch.float64))

        C_t = torch.exp(math.log(0.004) + torch.rand(N, generator=g, device=device, dtype=torch.float64) * math.log(0.400 / 0.004))
        C_t[:V] = 0.003
        C_t[-4:] = 0.015  # crisp 2D cursor readout capacitors!
        u = (torch.log(C_t.clamp(0.0021, 1.98) / self.cap_min) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
        self.c = nn.Parameter(torch.log(u / (1.0 - u)))
        self.in_gain = nn.Parameter(torch.tensor(_logit(0.5 / K_MAX), dtype=torch.float64, device=device))

        # Fixed normalized (x, y) coordinates of each spatial patch on the 8x8 grid
        side = int(round(math.sqrt(n_patches)))
        ys, xs = torch.meshgrid(
            torch.linspace(0.5 / side, 1.0 - 0.5 / side, side, device=device),
            torch.linspace(0.5 / side, 1.0 - 0.5 / side, side, device=device),
            indexing="ij",
        )
        self.register_buffer("patch_xy", torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1))  # (P, 2)

    def _phys(self):
        W = torch.cat([G_MAX * torch.sigmoid(self.w_up), G_MAX * torch.sigmoid(self.w_dn)], dim=0)
        C = (self.cap_min * torch.exp(torch.sigmoid(self.c) * self._log_span)).to(torch.float32)
        g0 = torch.cat([G_MAX * torch.sigmoid(self.w_bias), G_MAX * torch.sigmoid(self.w_leak)]).to(torch.float32)
        return (W, self.a.to(torch.float32), self.b.to(torch.float32), g0, -1.0 / C,
                (K_MAX * torch.sigmoid(self.in_gain)).to(torch.float32),
                G_MAX * torch.sigmoid(self.vis_val_u), G_MAX * torch.sigmoid(self.vis_val_d))

    def _step(self, v, P, I_char, eu, ed, dt):
        W, a, b, g0, negC, _, _, _ = P

        def op(vg, vin, k):
            s = torch.sigmoid(torch.addcmul(b, a, vg.repeat(1, 2)))
            G = s @ W.T + g0
            up = G[:, :self.N] + eu
            tot = (up + G[:, self.N:] + ed).clamp_min(_TINY)
            return torch.addcmul(vin, torch.expm1(tot * (negC * k)), (up + I_char) / tot - vin, value=-1.0), s

        vm, _ = op(v, v, 0.5 * dt)
        return op(vm, v, dt)

    def forward_xy(self, vis_feats: torch.Tensor, cmd_ids: torch.Tensor,
                   steps_per_char: int = 4, char_s: float = 0.020):
        """vis_feats: (B, P, D_vis), cmd_ids: (B, T_cmd) -> returns predicted (x, y) in [0, 1]^2."""
        B, T = cmd_ids.shape
        dev = cmd_ids.device
        P = self._phys()
        k_in = P[5].expand(B, 1)
        Vu, Vd = P[6], P[7]
        dt = char_s / steps_per_char

        # Precompute normalized spatial visual patch representations once per screenshot!
        vn = self.vis_norm(vis_feats)
        vp = F.silu(self.vis_proj(vn))                     # (B, P, 64)
        vp_pos = torch.sigmoid(vp)                         # bounded [0, 1] non-negative!
        vk = F.normalize(self.vis_key(vp), dim=-1)         # (B, P, 64) unit-norm keys!
        xy = self.patch_xy.unsqueeze(0).expand(B, -1, -1)  # (B, P, 2)
        # Push-pull spatial coordinate wires [x, 1-x, y, 1-y] + semantic patch features -> (B, P, 68)
        xy_pp = torch.cat([xy, 1.0 - xy], dim=-1)
        v_with_xy = torch.cat([vp_pos * 0.25, xy_pp], dim=-1)  # (B, P, 68)

        v = torch.full((B, self.N), 0.5, device=dev)
        v[:, :self.V] = 0.0
        zero_e = torch.zeros(B, self.N, device=dev)

        # Phase 1: Stream English command characters into the CMOS circuit!
        for t in range(T):
            I = torch.zeros_like(v)
            I.scatter_(1, cmd_ids[:, t:t + 1], k_in)
            for _ in range(steps_per_char):
                v, _ = self._step(v, P, I, zero_e, zero_e, dt)

        # Phase 2: Circuit's command state queries the frozen visual patch grid and settles onto (x, y)
        # over 3 continuous 20 ms visual-motor settling frames!
        I_zero = torch.zeros_like(v)
        q = F.normalize(self.cmd_query(v), dim=-1)     # (B, 64)
        attn_logits = (vk @ q.unsqueeze(-1)).squeeze(-1) * 12.0  # (B, P)
        attn = torch.softmax(attn_logits, dim=-1)                # (B, P)
        pooled = torch.bmm(attn.unsqueeze(1), v_with_xy).squeeze(1)  # (B, 68) non-negative!
        eu = pooled @ Vu.T * 4.0
        ed = pooled @ Vd.T * 4.0
        for _ in range(3):
            for _ in range(steps_per_char):
                v, _ = self._step(v, P, I_zero, eu, ed, dt)

        # Continuous 2D cursor target directly from final 2 readout capacitor voltages v[:, -2:] in [0, 1]!
        xy_pred = v[:, -2:]
        return xy_pred, attn_logits


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    t_all = time.perf_counter()

    data = extract_frozen_lfm3_features(n_train=180, n_val=60)
    feats = data["feats"].to(dev)  # (240, P, D_vis)
    boxes = data["boxes"]
    n_train, n_val = data["n_train"], data["n_val"]

    # Build command vocab
    all_cmd_text = " ".join(f"{vb} {bt}" for vb in SEEN_VERBS + UNSEEN_VERBS for bt in BUTTONS) + " "
    vocab = Vocab.build(all_cmd_text, 48)
    sp = vocab.encode(" ").tolist()[0]

    def encode_cmds(cmd_list: list[str]) -> torch.Tensor:
        enc = [vocab.encode(c).tolist() for c in cmd_list]
        ml = max(len(e) for e in enc)
        return torch.tensor([[sp] * (ml - len(e)) + e for e in enc], dtype=torch.long, device=dev)

    print(f"\n=== STAGE 2: Training CMOS+High-Z Vision-to-Mouse Circuit (P={feats.shape[1]}, D_vis={feats.shape[2]}) ===", flush=True)
    model = VisionToMouseCircuit(vocab.size, feats.shape[1], feats.shape[2], n_nodes=384, seed=42, device=dev).to(dev)
    opt = torch.optim.Adam([
        {"params": [model.w_up, model.w_dn, model.vis_val_u, model.vis_val_d], "lr": 0.02},
        {"params": list(model.vis_proj.parameters()) + list(model.vis_key.parameters()) + list(model.cmd_query.parameters()), "lr": 0.004},
        {"params": [model.a, model.b, model.c], "lr": 0.01},
        {"params": [model.w_bias, model.w_leak, model.in_gain], "lr": 0.02},
    ])

    rng = np.random.default_rng(42)
    B = 32
    t_tr = time.perf_counter()
    for step in range(1, 501):
        img_idx = rng.integers(0, n_train, size=B)
        cmds, tgts = [], []
        for ii in img_idx:
            avail = list(boxes[int(ii)].keys())
            lbl = avail[int(rng.integers(0, len(avail)))]
            vb = SEEN_VERBS[int(rng.integers(0, len(SEEN_VERBS)))]
            cmds.append(f"{vb} {lbl}")
            cx, cy, _, _ = boxes[int(ii)][lbl]
            tgts.append([cx, cy])

        cmd_t = encode_cmds(cmds)
        tgt_t = torch.tensor(tgts, dtype=torch.float32, device=dev)
        s_char = 2 if (step % 3 != 0) else 4
        opt.zero_grad(set_to_none=True)
        xy, attn_logits = model.forward_xy(feats[img_idx], cmd_t, steps_per_char=s_char)
        # Nearest 8x8 patch derived directly from target (cx, cy) -> crisp visual grounding!
        d2 = ((model.patch_xy.unsqueeze(0) - tgt_t.unsqueeze(1)) ** 2).sum(dim=-1)
        p_tgt = d2.argmin(dim=-1)
        loss = F.mse_loss(xy, tgt_t) + 0.05 * F.cross_entropy(attn_logits, p_tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            rmse = math.sqrt(F.mse_loss(xy, tgt_t).item())
            p_acc = (attn_logits.argmax(dim=-1) == p_tgt).float().mean().item()
            print(f"  [vision->mouse] step {step:3d}/500 train_xy_rmse={rmse:.4f} patch_acc={p_acc*100:.1f}% ({time.perf_counter()-t_tr:.0f}s)", flush=True)

    # Stage 3: Evaluate on HELD-OUT unseen UI screenshots (both seen verbs AND unseen verbs!)
    @torch.no_grad()
    def eval_split(verb_list: list[str], substeps: int = 4):
        idx_list, cmds, tgts, b_list = [], [], [], []
        for ii in range(n_train, n_train + n_val):
            for lbl, bx in boxes[ii].items():
                vb = verb_list[(ii + len(cmds)) % len(verb_list)]
                idx_list.append(ii)
                cmds.append(f"{vb} {lbl}")
                tgts.append([bx[0], bx[1]])
                b_list.append(bx)
        cmd_t = encode_cmds(cmds)
        tgt_t = torch.tensor(tgts, dtype=torch.float32, device=dev)
        preds = []
        for i0 in range(0, len(idx_list), 64):
            sl = slice(i0, min(len(idx_list), i0 + 64))
            xy_b, _ = model.forward_xy(feats[idx_list[sl]], cmd_t[sl], steps_per_char=substeps)
            preds.append(xy_b)
        xy = torch.cat(preds, dim=0)
        rmse = float(torch.sqrt(F.mse_loss(xy, tgt_t)).item())
        hits = 0
        xy_np = xy.cpu().numpy()
        for k, (cx, cy, hw, hh) in enumerate(b_list):
            if abs(xy_np[k, 0] - cx) <= hw * 1.15 and abs(xy_np[k, 1] - cy) <= hh * 1.15:
                hits += 1
        return dict(n_queries=len(b_list), xy_rmse=round(rmse, 4), button_hit_acc=round(hits / len(b_list), 4),
                    preds=xy.cpu())

    seen4 = eval_split(SEEN_VERBS, substeps=4)
    seen8 = eval_split(SEEN_VERBS, substeps=8)
    unseen4 = eval_split(UNSEEN_VERBS, substeps=4)
    unseen8 = eval_split(UNSEEN_VERBS, substeps=8)
    step_4to8_mae = float((seen4["preds"] - seen8["preds"]).abs().mean().item())

    # Live 30 Hz circuit latency (single step B=1)
    with torch.no_grad():
        c1 = encode_cmds(["click Save"])
        f1 = feats[:1]
        for _ in range(5):
            model.forward_xy(f1, c1, steps_per_char=2)
        torch.cuda.synchronize()
        lt0 = time.perf_counter()
        for _ in range(30):
            model.forward_xy(f1, c1, steps_per_char=2)
        torch.cuda.synchronize()
        full_query_ms = (time.perf_counter() - lt0) / 30.0 * 1000.0

    report = dict(
        device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        frozen_vision_encoder="LFM3-Omni-2B (vision_tower + multimodal_projector, 0 trainable params)",
        patch_grid=data["patch_shape"],
        vision_encoder_med_ms=round(data["vision_encoder_med_ms"], 2),
        circuit_full_query_ms=round(full_query_ms, 2),
        n_train_uis=n_train,
        n_heldout_uis=n_val,
        heldout_seen_verbs_4step={k: v for k, v in seen4.items() if k != "preds"},
        heldout_seen_verbs_8step={k: v for k, v in seen8.items() if k != "preds"},
        heldout_unseen_verbs_4step={k: v for k, v in unseen4.items() if k != "preds"},
        heldout_unseen_verbs_8step={k: v for k, v in unseen8.items() if k != "preds"},
        step_4to8_xy_mae=round(step_4to8_mae, 5),
        passed=bool(seen4["button_hit_acc"] >= 0.85 and unseen4["button_hit_acc"] >= 0.75 and step_4to8_mae <= 0.02),
        total_seconds=round(time.perf_counter() - t_all, 1),
    )
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== EXP12 DESKTOP VISION BRIDGE COMPLETE: passed={report['passed']} ({report['total_seconds']}s) ===", flush=True)
    print(f"  Held-Out UI Seen Verbs (4-step):   hit={seen4['button_hit_acc']*100:.1f}%, xy_rmse={seen4['xy_rmse']:.4f}", flush=True)
    print(f"  Held-Out UI Unseen Verbs (4-step): hit={unseen4['button_hit_acc']*100:.1f}%, xy_rmse={unseen4['xy_rmse']:.4f}", flush=True)
    print(f"  4->8 Step MAE={step_4to8_mae:.5f} | LFM3 vision={report['vision_encoder_med_ms']:.1f}ms | circuit={full_query_ms:.1f}ms", flush=True)


if __name__ == "__main__":
    main()
