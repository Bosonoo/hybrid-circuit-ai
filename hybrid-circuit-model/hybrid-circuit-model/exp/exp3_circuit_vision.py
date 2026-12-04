"""Track 3 v4: Hierarchical Pure-Circuit Continuous Vision (Retina -> Stamped V1 -> Stamped V2 -> Cortex).

Zero CNNs, zero ViT linear projections — 100% exact-ODE conductance-capacitor physics:
  - Organ 0 (Retina): 256 fast (8 ms) + 256 slow (55 ms) photoreceptors with ON/OFF bipolar gates.
  - Organ 1 (Stamped V1 — Local Edges): 8x8 = 64 copies of ONE 16-capacitor local 4x4 conductance cell.
  - Organ 2 (Stamped V2 — Shape Parts / Corners / Hollow Centers / Junctions): 4x4 = 16 copies of ONE
    24-capacitor conductance cell reading local 4x4 overlapping V1 patches (effective 10x10 pixel RF!).
  - Organ 3 (Visual Cortex & Output): 160 dense capacitors reading global-pooled V2 + 4x4 spatial V2
    via pure gated-rail conductances, driving physical output capacitor voltages directly!

Writes runs/exp3_circuit_vision.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.circuit import G_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

_TINY = 1e-30
OUT_PATH = ROOT / "runs" / "exp3_circuit_vision.json"
_GRID_Y, _GRID_X = np.mgrid[-1:1:16j, -1:1:16j].astype(np.float32)


def render_shape(shape_idx: int, cx: float, cy: float, radius: float = 0.28, contrast: float = 1.0) -> np.ndarray:
    dx = _GRID_X - cx
    dy = _GRID_Y - cy
    r = radius
    if shape_idx == 0:  # filled circle
        d = np.sqrt(dx * dx + dy * dy) - r
        img = np.clip(0.5 - d * 9.0, 0.0, 1.0)
    elif shape_idx == 1:  # hollow square
        linf = np.maximum(np.abs(dx), np.abs(dy))
        outer = np.clip(0.5 - (linf - r * 1.05) * 9.0, 0.0, 1.0)
        inner = np.clip(0.5 - (linf - r * 0.45) * 9.0, 0.0, 1.0)
        img = np.clip(outer - 0.90 * inner, 0.0, 1.0)
    elif shape_idx == 2:  # triangle
        y_rel = (dy + 0.2 * r) / (r * 1.25)
        x_rel = np.abs(dx) / (r * 1.15)
        inside = np.minimum(1.0 - y_rel, np.minimum(y_rel + 0.75, 0.55 * (1.0 - y_rel) + 0.45 - x_rel))
        img = np.clip(inside * 6.0, 0.0, 1.0)
    elif shape_idx == 3:  # cross / plus
        arm_h = np.clip(0.5 - (np.maximum(np.abs(dy) - r * 0.28, np.abs(dx) - r * 1.12)) * 10.0, 0.0, 1.0)
        arm_v = np.clip(0.5 - (np.maximum(np.abs(dx) - r * 0.28, np.abs(dy) - r * 1.12)) * 10.0, 0.0, 1.0)
        img = np.maximum(arm_h, arm_v)
    else:
        raise ValueError(shape_idx)
    return (img * contrast).astype(np.float32)


def make_static_dataset(n_samples: int, seed: int, noise_std: float = 0.0):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n_samples, 256), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)
    coords = np.zeros((n_samples, 2), dtype=np.float32)
    for i in range(n_samples):
        s = int(rng.integers(0, 4))
        cx = float(rng.uniform(-0.55, 0.55))
        cy = float(rng.uniform(-0.55, 0.55))
        rad = float(rng.uniform(0.26, 0.34))
        con = float(rng.uniform(0.70, 1.0))
        im = render_shape(s, cx, cy, radius=rad, contrast=con)
        if noise_std > 0:
            im = np.clip(im + rng.normal(0.0, noise_std, size=im.shape).astype(np.float32), 0.0, 1.2)
        imgs[i] = im.reshape(-1)
        labels[i] = s
        coords[i] = [cx, cy]
    return imgs, labels, coords


def make_video_episodes(n_episodes: int, n_frames: int, seed: int, noise_std: float = 0.03):
    rng = np.random.default_rng(seed)
    frames = np.zeros((n_episodes, n_frames, 256), dtype=np.float32)
    tgt_pos = np.zeros((n_episodes, n_frames, 2), dtype=np.float32)
    tgt_vel = np.zeros((n_episodes, n_frames, 2), dtype=np.float32)
    dt = 1.0 / 30.0
    for ep in range(n_episodes):
        ph_t = rng.uniform(0, 2 * math.pi, size=2)
        fr_t = rng.uniform(0.35, 0.65, size=2)
        ph_d = rng.uniform(0, 2 * math.pi, size=2)
        fr_d = rng.uniform(0.40, 0.75, size=2)
        for f in range(n_frames):
            t = f * dt
            tx = 0.55 * math.sin(2 * math.pi * fr_t[0] * t + ph_t[0])
            ty = 0.55 * math.sin(2 * math.pi * fr_t[1] * t + ph_t[1])
            vx = 0.55 * 2 * math.pi * fr_t[0] * math.cos(2 * math.pi * fr_t[0] * t + ph_t[0])
            vy = 0.55 * 2 * math.pi * fr_t[1] * math.cos(2 * math.pi * fr_t[1] * t + ph_t[1])
            dx = 0.55 * math.sin(2 * math.pi * fr_d[0] * t + ph_d[0])
            dy = 0.55 * math.sin(2 * math.pi * fr_d[1] * t + ph_d[1])
            im_t = render_shape(0, tx, ty, radius=0.29, contrast=1.0)
            im_d = render_shape(3, dx, dy, radius=0.29, contrast=1.0)
            im = np.clip(np.maximum(im_t, im_d) + rng.normal(0.0, noise_std, size=(16, 16)).astype(np.float32), 0.0, 1.2)
            frames[ep, f] = im.reshape(-1)
            tgt_pos[ep, f] = [tx, ty]
            tgt_vel[ep, f] = [vx, vy]
    return frames, tgt_pos, tgt_vel


class HierarchicalStampedVision(nn.Module):
    """Pure conductance-capacitor vision hierarchy: Retina -> Stamped V1 (8x8) -> Stamped V2 (4x4) -> Cortex."""

    def __init__(self, v1_ch: int = 16, v2_ch: int = 24, n_ctx: int = 160, seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.n_pix = 256
        self.v1_ch, self.v2_ch, self.n_ctx = v1_ch, v2_ch, n_ctx
        self.cap_min, self.cap_max = 0.004, 1.0
        self._log_span = math.log(self.cap_max / self.cap_min)
        g = torch.Generator(device=device).manual_seed(seed)

        # V1 patch indices on padded 18x18 retina: 8x8 stride-2 grid of 4x4 patches
        p1 = [[(gy * 2 + dr) * 18 + (gx * 2 + dc) for dr in range(4) for dc in range(4)]
              for gy in range(8) for gx in range(8)]
        self.register_buffer("p1_idx", torch.tensor(p1, dtype=torch.long, device=device))  # (64, 16)

        # V2 patch indices on padded 10x10 V1 grid: 4x4 stride-2 grid of 4x4 V1 patches (sees 10x10 pixels!)
        p2 = [[(gy * 2 + dr) * 10 + (gx * 2 + dc) for dr in range(4) for dc in range(4)]
              for gy in range(4) for gx in range(4)]
        self.register_buffer("p2_idx", torch.tensor(p2, dtype=torch.long, device=device))  # (16, 16)

        # Organ 0: Dual-tau ON/OFF Retina
        self.ret_gain = nn.Parameter(torch.tensor(1.0, device=device))
        self.ret_leak_fast = nn.Parameter(torch.tensor(_logit(0.85), device=device))
        self.ret_leak_slow = nn.Parameter(torch.tensor(_logit(0.80), device=device))
        self.ret_c_fast = nn.Parameter(torch.tensor(-2.4, device=device))
        self.ret_c_slow = nn.Parameter(torch.tensor(-0.1, device=device))
        self.ret_a_on = nn.Parameter(torch.tensor(10.0, device=device))
        self.ret_b_on = nn.Parameter(torch.tensor(-4.0, device=device))
        self.ret_a_off = nn.Parameter(torch.tensor(-10.0, device=device))
        self.ret_b_off = nn.Parameter(torch.tensor(4.0, device=device))

        def mk_stamped_cell(n_ch, in_dim):
            mi = _logit(min(0.5, 1.0 / (0.3 * in_dim)))
            ml = _logit(min(0.5, 0.3 / (0.3 * n_ch)))
            iu = nn.Parameter(torch.empty(n_ch, in_dim, device=device).normal_(mi, 1.4, generator=g))
            id_ = nn.Parameter(torch.empty(n_ch, in_dim, device=device).normal_(mi, 1.4, generator=g))
            lu = nn.Parameter(torch.empty(n_ch, n_ch, device=device).normal_(ml, 0.9, generator=g))
            ld = nn.Parameter(torch.empty(n_ch, n_ch, device=device).normal_(ml, 0.9, generator=g))
            sgn = torch.where(torch.rand(n_ch, generator=g, device=device) < 0.5, -1.0, 1.0)
            a = nn.Parameter(sgn * (7.0 + 4.0 * torch.rand(n_ch, generator=g, device=device)))
            b = nn.Parameter(-a.data * (0.35 + 0.3 * torch.rand(n_ch, generator=g, device=device)))
            c = nn.Parameter(torch.randn(n_ch, generator=g, device=device) * 0.4 - 2.0)  # fast ~10 ms!
            wb = nn.Parameter(torch.full((n_ch,), _logit(0.02), device=device))
            wl = nn.Parameter(torch.full((n_ch,), _logit(0.02), device=device))
            return nn.ParameterDict(dict(iu=iu, id=id_, lu=lu, ld=ld, a=a, b=b, c=c, wb=wb, wl=wl))

        # Organ 1: Stamped V1 cell (16 ch, reads 16x4=64 local ON/OFF fast/slow retinal gates)
        self.v1 = mk_stamped_cell(v1_ch, 16 * 4)
        # Organ 2: Stamped V2 cell (24 ch, reads 16x16=256 local V1 gates -> sees 10x10 pixel shape parts!)
        self.v2 = mk_stamped_cell(v2_ch, 16 * v1_ch)

        # Organ 3: Visual Cortex (160 capacitors) reading:
        #   - global mean of V2 across 4x4 grid (24 wires) + global max-like sharp sum (24 wires)
        #   - full 4x4 spatial V2 map (16 * 24 = 384 wires) -> total 408 pure gated-rail wires!
        bus_dim = v2_ch + 16 * v2_ch
        mc = _logit(min(0.5, 1.0 / (0.3 * bus_dim)))
        self.v2_to_ctx_up = nn.Parameter(torch.empty(n_ctx, bus_dim, device=device).normal_(mc, 1.1, generator=g))
        self.v2_to_ctx_dn = nn.Parameter(torch.empty(n_ctx, bus_dim, device=device).normal_(mc, 1.1, generator=g))
        mr = _logit(min(0.5, 0.5 / (0.3 * n_ctx)))
        self.ctx_up = nn.Parameter(torch.empty(n_ctx, n_ctx, device=device).normal_(mr, 0.9, generator=g))
        self.ctx_dn = nn.Parameter(torch.empty(n_ctx, n_ctx, device=device).normal_(mr, 0.9, generator=g))
        sgc = torch.where(torch.rand(n_ctx, generator=g, device=device) < 0.5, -1.0, 1.0)
        ac = sgc * (6.0 + 4.0 * torch.rand(n_ctx, generator=g, device=device))
        self.ctx_a = nn.Parameter(ac)
        self.ctx_b = nn.Parameter(-ac * (0.3 + 0.4 * torch.rand(n_ctx, generator=g, device=device)))
        self.ctx_c = nn.Parameter(torch.randn(n_ctx, generator=g, device=device) * 0.7 - 1.2)
        self.ctx_bias = nn.Parameter(torch.full((n_ctx,), _logit(0.02), device=device))
        self.ctx_leak = nn.Parameter(torch.full((n_ctx,), _logit(0.02), device=device))

        self.beta_cls = nn.Parameter(torch.tensor(12.0, device=device))
        self.pos_scale = nn.Parameter(torch.tensor(1.6, device=device))
        self.vel_scale = nn.Parameter(torch.tensor(3.0, device=device))

    def _cap(self, c):
        return self.cap_min * torch.exp(torch.sigmoid(c) * self._log_span)

    def rest_state(self, B: int):
        dev = self.beta_cls.device
        return (
            torch.zeros(B, 2, self.n_pix, device=dev),
            torch.full((B, 64, self.v1_ch), 0.5, device=dev),
            torch.full((B, 16, self.v2_ch), 0.5, device=dev),
            torch.full((B, self.n_ctx), 0.5, device=dev),
        )

    def physical(self):
        def phys_cell(cell):
            return (G_MAX * torch.sigmoid(cell["iu"]), G_MAX * torch.sigmoid(cell["id"]),
                    G_MAX * torch.sigmoid(cell["lu"]), G_MAX * torch.sigmoid(cell["ld"]),
                    G_MAX * torch.sigmoid(cell["wb"]), G_MAX * torch.sigmoid(cell["wl"]),
                    -1.0 / self._cap(cell["c"]))
        return (
            F.softplus(self.ret_gain), G_MAX * torch.sigmoid(self.ret_leak_fast), G_MAX * torch.sigmoid(self.ret_leak_slow),
            -1.0 / self._cap(self.ret_c_fast), -1.0 / self._cap(self.ret_c_slow),
            phys_cell(self.v1), phys_cell(self.v2),
            G_MAX * torch.sigmoid(self.v2_to_ctx_up), G_MAX * torch.sigmoid(self.v2_to_ctx_dn),
            G_MAX * torch.sigmoid(self.ctx_up), G_MAX * torch.sigmoid(self.ctx_dn),
            G_MAX * torch.sigmoid(self.ctx_bias), G_MAX * torch.sigmoid(self.ctx_leak),
            -1.0 / self._cap(self.ctx_c), F.softplus(self.pos_scale), F.softplus(self.vel_scale),
        )

    def _one_pass(self, P, st_g, st, pixels, dt):
        (rg, gf, gs, nCf, nCs, p1, p2, vc_u, vc_d, cc_u, cc_d, ctx_b0, ctx_l0, nCc, _, _) = P
        vr_g, v1_g, v2_g, vc_g = st_g
        vr, v1, v2, vc = st
        B = vr.shape[0]

        # 1. Dual-tau Retina
        I_p = pixels * rg
        vr_f = torch.addcmul(vr[:, 0], torch.expm1(gf * (nCf * dt)), I_p / gf.clamp_min(_TINY) - vr[:, 0], value=-1.0)
        vr_s = torch.addcmul(vr[:, 1], torch.expm1(gs * (nCs * dt)), I_p / gs.clamp_min(_TINY) - vr[:, 1], value=-1.0)
        vr_n = torch.stack([vr_f, vr_s], dim=1)

        s4 = torch.stack([
            torch.sigmoid(self.ret_a_on * vr_g[:, 0] + self.ret_b_on),
            torch.sigmoid(self.ret_a_off * vr_g[:, 0] + self.ret_b_off),
            torch.sigmoid(self.ret_a_on * vr_g[:, 1] + self.ret_b_on),
            torch.sigmoid(self.ret_a_off * vr_g[:, 1] + self.ret_b_off),
        ], dim=1).reshape(B, 4, 16, 16)
        patches1 = F.pad(s4, (1, 1, 1, 1), value=0.0).reshape(B, 4, 324)[:, :, self.p1_idx].permute(0, 2, 1, 3).reshape(B, 64, 64)

        # 2. Stamped V1 (8x8)
        iu1, id1, lu1, ld1, b1, l1, nC1 = p1
        s_v1 = torch.sigmoid(torch.addcmul(self.v1["b"], self.v1["a"], v1_g))
        up1 = patches1 @ iu1.T + s_v1 @ lu1.T + b1
        dn1 = patches1 @ id1.T + s_v1 @ ld1.T + l1
        tot1 = (up1 + dn1).clamp_min(_TINY)
        v1_n = torch.addcmul(v1, torch.expm1(tot1 * (nC1 * dt)), up1 / tot1 - v1, value=-1.0)

        # 3. Stamped V2 (4x4 reading 4x4 overlapping V1 patches -> 10x10 pixel RF!)
        s_v1_grid = s_v1.reshape(B, 8, 8, self.v1_ch).permute(0, 3, 1, 2)  # (B, v1_ch, 8, 8)
        s_v1_pad = F.pad(s_v1_grid, (1, 1, 1, 1), value=0.0).reshape(B, self.v1_ch, 100)
        patches2 = s_v1_pad[:, :, self.p2_idx].permute(0, 2, 1, 3).reshape(B, 16, 16 * self.v1_ch)
        iu2, id2, lu2, ld2, b2, l2, nC2 = p2
        s_v2 = torch.sigmoid(torch.addcmul(self.v2["b"], self.v2["a"], v2_g))
        up2 = patches2 @ iu2.T + s_v2 @ lu2.T + b2
        dn2 = patches2 @ id2.T + s_v2 @ ld2.T + l2
        tot2 = (up2 + dn2).clamp_min(_TINY)
        v2_n = torch.addcmul(v2, torch.expm1(tot2 * (nC2 * dt)), up2 / tot2 - v2, value=-1.0)

        # 4. Visual Cortex reading global pooled V2 + 4x4 spatial V2
        s_bus = torch.cat([s_v2.mean(dim=1), s_v2.reshape(B, 16 * self.v2_ch)], dim=-1)
        s_ctx = torch.sigmoid(torch.addcmul(self.ctx_b, self.ctx_a, vc_g))
        up_c = s_bus @ vc_u.T + s_ctx @ cc_u.T + ctx_b0
        dn_c = s_bus @ vc_d.T + s_ctx @ cc_d.T + ctx_l0
        tot_c = (up_c + dn_c).clamp_min(_TINY)
        vc_n = torch.addcmul(vc, torch.expm1(tot_c * (nCc * dt)), up_c / tot_c - vc, value=-1.0)
        return (vr_n, v1_n, v2_n, vc_n)

    def step_frame(self, st, pixels, P=None, substeps: int = 2, dt_frame: float = 1.0 / 30.0):
        if P is None:
            P = self.physical()
        dt = dt_frame / substeps
        for _ in range(substeps):
            st1 = self._one_pass(P, st, st, pixels, dt)
            st_mid = tuple(torch.lerp(a, b, 0.5) for a, b in zip(st, st1))
            st = self._one_pass(P, st_mid, st, pixels, dt)
        vc = st[3]
        ps, vs = P[-2], P[-1]
        cls_logits = self.beta_cls * vc[:, 0:4]
        pos_pred = torch.stack([ps * (vc[:, 4] - vc[:, 5]), ps * (vc[:, 6] - vc[:, 7])], dim=-1)
        vel_pred = torch.stack([vs * (vc[:, 8] - vc[:, 9]), vs * (vc[:, 10] - vc[:, 11])], dim=-1)
        return st, cls_logits, pos_pred, vel_pred


def run_task_3a(dev: str = "cuda") -> dict:
    print("\n=== TASK 3A v4: Hierarchical Retina -> V1 -> V2 -> Cortex Pure-Circuit Vision ===", flush=True)
    torch.manual_seed(42)
    model = HierarchicalStampedVision(v1_ch=16, v2_ch=24, n_ctx=160, seed=42, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.025)

    tr_im, tr_lbl, tr_xy = make_static_dataset(4000, seed=100, noise_std=0.04)
    te_clean = make_static_dataset(400, seed=200, noise_std=0.0)
    te_noisy = make_static_dataset(400, seed=201, noise_std=0.10)
    tr_im_t, tr_lbl_t, tr_xy_t = torch.from_numpy(tr_im).to(dev), torch.from_numpy(tr_lbl).to(dev), torch.from_numpy(tr_xy).to(dev)

    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    for step in range(1, 561):
        lr = 0.025 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * step / 560.0)))
        for grp in opt.param_groups:
            grp["lr"] = lr
        idx = rng.integers(0, len(tr_im), size=64)
        pix, lbl, xy = tr_im_t[idx], tr_lbl_t[idx], tr_xy_t[idx]
        P = model.physical()
        st = model.rest_state(64)
        sub = 2 if (step % 2 == 0) else 4
        for _ in range(5):
            st, cls_logits, pos_pred, _ = model.step_frame(st, pix, P=P, substeps=sub)
        loss_cls = F.cross_entropy(cls_logits, lbl)
        loss_xy = F.mse_loss(pos_pred, xy)
        loss = 2.5 * loss_cls + 4.0 * loss_xy
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 140 == 0:
            acc = (cls_logits.argmax(-1) == lbl).float().mean().item()
            print(f"  step {step:3d}/560  cls_loss={loss_cls.item():.3f}  acc={acc*100:.1f}%  xy_rmse={math.sqrt(loss_xy.item()):.3f}", flush=True)

    @torch.no_grad()
    def eval_static(dataset, substeps=4):
        im, lbl, xy = dataset
        im_t, lbl_t, xy_t = torch.from_numpy(im).to(dev), torch.from_numpy(lbl).to(dev), torch.from_numpy(xy).to(dev)
        P = model.physical()
        st = model.rest_state(len(im))
        for _ in range(5):
            st, cls_logits, pos_pred, _ = model.step_frame(st, im_t, P=P, substeps=substeps)
        preds = cls_logits.argmax(-1)
        return float((preds == lbl_t).float().mean().item()), math.sqrt(float(F.mse_loss(pos_pred, xy_t).item())), preds.cpu(), pos_pred.cpu()

    acc4, rmse4, p4, xy4 = eval_static(te_clean, substeps=4)
    acc8, rmse8, p8, xy8 = eval_static(te_clean, substeps=8)
    acc_n, rmse_n, _, _ = eval_static(te_noisy, substeps=4)
    step_agree = float((p4 == p8).float().mean().item())
    step_xy_diff = float((xy4 - xy8).abs().mean().item())
    sec = time.perf_counter() - t0
    print(f"  Task 3A Clean (4-step): acc={acc4*100:.1f}%  xy_rmse={rmse4:.3f} | 8-step: acc={acc8*100:.1f}% (agree={step_agree*100:.1f}%, xy_diff={step_xy_diff:.4f})", flush=True)
    print(f"  Task 3A Noisy (sigma=0.10): acc={acc_n*100:.1f}%  xy_rmse={rmse_n:.3f} ({sec:.1f}s)", flush=True)
    return dict(
        clean_4step_acc=acc4, clean_4step_xy_rmse=rmse4,
        clean_8step_acc=acc8, clean_8step_xy_rmse=rmse8,
        step_4to8_cls_agreement=step_agree, step_4to8_xy_mae=step_xy_diff,
        noisy_sigma010_acc=acc_n, noisy_sigma010_xy_rmse=rmse_n,
        train_seconds=round(sec, 1),
        passed=(acc4 >= 0.90) and (rmse4 <= 0.12) and (acc_n >= 0.85) and (step_agree >= 0.95) and (step_xy_diff <= 0.04),
    )


def run_task_3b(dev: str = "cuda") -> dict:
    print("\n=== TASK 3B v4: Hierarchical V1->V2 30 Hz Moving Video -> Track Circle (Ignore Cross) ===", flush=True)
    torch.manual_seed(43)
    model = HierarchicalStampedVision(v1_ch=16, v2_ch=24, n_ctx=160, seed=43, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.025)

    tr_fr, tr_tp, tr_tv = make_video_episodes(160, 60, seed=300, noise_std=0.03)
    te_fr, te_tp, te_tv = make_video_episodes(24, 60, seed=400, noise_std=0.03)
    tr_fr_t, tr_tp_t, tr_tv_t = torch.from_numpy(tr_fr).to(dev), torch.from_numpy(tr_tp).to(dev), torch.from_numpy(tr_tv).to(dev)

    rng = np.random.default_rng(43)
    t0 = time.perf_counter()
    for step in range(1, 441):
        lr = 0.025 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * step / 440.0)))
        for grp in opt.param_groups:
            grp["lr"] = lr
        idx = rng.integers(0, len(tr_fr), size=20)
        t_s = int(rng.integers(0, 60 - 24))
        fr, tp, tv = tr_fr_t[idx, t_s:t_s + 24], tr_tp_t[idx, t_s:t_s + 24], tr_tv_t[idx, t_s:t_s + 24]
        P = model.physical()
        st = model.rest_state(20)
        sub = 2 if (step % 2 == 0) else 4
        with torch.no_grad():
            for t in range(6):
                st, _, _, _ = model.step_frame(st, fr[:, t], P=P, substeps=sub)
        st = tuple(x.detach() for x in st)
        pps, vps = [], []
        for t in range(6, 24):
            st, _, pp, vp = model.step_frame(st, fr[:, t], P=P, substeps=sub)
            pps.append(pp); vps.append(vp)
        pp_t, vp_t = torch.stack(pps, dim=1), torch.stack(vps, dim=1)
        loss_p = F.mse_loss(pp_t, tp[:, 6:])
        loss_v = F.mse_loss(vp_t, tv[:, 6:])
        loss = 2.5 * loss_p + 0.8 * loss_v
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 110 == 0:
            print(f"  step {step:3d}/440  pos_rmse={math.sqrt(loss_p.item()):.3f}  vel_rmse={math.sqrt(loss_v.item()):.3f}", flush=True)

    @torch.no_grad()
    def eval_video(substeps=4):
        fr_t, tp_t, tv_t = torch.from_numpy(te_fr).to(dev), torch.from_numpy(te_tp).to(dev), torch.from_numpy(te_tv).to(dev)
        P = model.physical()
        st = model.rest_state(len(te_fr))
        pps, vps = [], []
        for t in range(60):
            st, _, pp, vp = model.step_frame(st, fr_t[:, t], P=P, substeps=substeps)
            pps.append(pp); vps.append(vp)
        pp_t = torch.stack(pps, dim=1)[:, 10:]
        vp_t = torch.stack(vps, dim=1)[:, 10:]
        gt_p, gt_v = tp_t[:, 10:], tv_t[:, 10:]
        pos_rmse = math.sqrt(float(F.mse_loss(pp_t, gt_p).item()))
        vel_rmse = math.sqrt(float(F.mse_loss(vp_t, gt_v).item()))
        ss_res = float((vp_t - gt_v).pow(2).sum().item())
        ss_tot = float((gt_v - gt_v.mean(dim=(0, 1), keepdim=True)).pow(2).sum().item())
        vel_r2 = 1.0 - ss_res / (ss_tot + 1e-9)

        gx = torch.from_numpy(_GRID_X.reshape(1, 1, 256)).to(dev)
        gy = torch.from_numpy(_GRID_Y.reshape(1, 1, 256)).to(dev)
        mass = fr_t[:, 10:].sum(dim=-1).clamp_min(1e-6)
        com_p = torch.stack([(fr_t[:, 10:] * gx).sum(dim=-1) / mass, (fr_t[:, 10:] * gy).sum(dim=-1) / mass], dim=-1)
        com_rmse = math.sqrt(float(F.mse_loss(com_p, gt_p).item()))

        cursor = torch.zeros(len(te_fr), 2, device=dev)
        cvel = torch.zeros(len(te_fr), 2, device=dev)
        dt = 1.0 / 30.0
        track_errs = []
        for t in range(50):
            u_m = 4.5 * (pp_t[:, t] - cursor) + 0.6 * (vp_t[:, t] - cvel)
            cvel = cvel + (-2.2 * cvel + 3.2 * u_m.clamp(-2.0, 2.0)) * dt
            cursor = (cursor + cvel * dt).clamp(-1.2, 1.2)
            if t >= 10:
                track_errs.append(float((cursor - gt_p[:, t]).norm(dim=-1).mean().item()))
        return dict(pos_rmse=pos_rmse, vel_rmse=vel_rmse, vel_r2=vel_r2, com_floor_rmse=com_rmse,
                    closed_loop_mouse_err=float(np.mean(track_errs)), pp=pp_t.cpu())

    e4 = eval_video(substeps=4)
    e8 = eval_video(substeps=8)
    step_pos_diff = float((e4["pp"] - e8["pp"]).abs().mean().item())

    with torch.no_grad():
        P_live = model.physical()
        st1 = model.rest_state(1)
        f1 = torch.from_numpy(te_fr[:1, 0]).to(dev)
        for _ in range(15):
            st1, _, _, _ = model.step_frame(st1, f1, P=P_live, substeps=2)
        torch.cuda.synchronize()
        t_l = time.perf_counter()
        for _ in range(100):
            st1, _, _, _ = model.step_frame(st1, f1, P=P_live, substeps=2)
        torch.cuda.synchronize()
    live_ms = (time.perf_counter() - t_l) / 100.0 * 1000.0
    sec = time.perf_counter() - t0
    print(f"  Task 3B Video (4-step): pos_rmse={e4['pos_rmse']:.3f} (CoM floor={e4['com_floor_rmse']:.3f}), "
          f"vel_R2={e4['vel_r2']:.3f}, closed_loop_mouse_err={e4['closed_loop_mouse_err']:.3f}", flush=True)
    print(f"  Task 3B 4->8 pos_mae={step_pos_diff:.4f}, live 30 Hz vision step={live_ms:.2f} ms ({sec:.1f}s)", flush=True)
    return dict(
        pos_rmse_4step=e4["pos_rmse"], pos_rmse_8step=e8["pos_rmse"],
        com_brightness_floor_rmse=e4["com_floor_rmse"],
        vel_rmse_4step=e4["vel_rmse"], vel_r2_4step=e4["vel_r2"], vel_r2_8step=e8["vel_r2"],
        closed_loop_mouse_err=e4["closed_loop_mouse_err"],
        step_4to8_pos_mae=step_pos_diff,
        live_30hz_vision_step_ms=live_ms,
        train_seconds=round(sec, 1),
        passed=(e4["pos_rmse"] < 0.14) and (e4["pos_rmse"] < 0.5 * e4["com_floor_rmse"]) and (e4["vel_r2"] >= 0.70) and (step_pos_diff <= 0.05),
    )


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    res_3a = run_task_3a(dev=dev)
    res_3b = run_task_3b(dev=dev)
    report = dict(
        device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        task_3a_static_pictures=res_3a,
        task_3b_moving_video_to_mouse=res_3b,
        all_passed=bool(res_3a["passed"] and res_3b["passed"]),
        total_seconds=round(time.perf_counter() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== TRACK 3 v4 COMPLETE: 3A={'PASS' if res_3a['passed'] else 'FAIL'} | 3B={'PASS' if res_3b['passed'] else 'FAIL'} ({report['total_seconds']}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
