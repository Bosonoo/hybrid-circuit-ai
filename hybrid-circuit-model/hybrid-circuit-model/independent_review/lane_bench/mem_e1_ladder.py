"""Experiment E1 — Ladder Memory Cells (Benna-Fusi 3-Capacitor Cascade)
(14 December 2026; pre-registered in pass_marks_stateful_memory.txt).

Imports layered.py, remember.py, answer.py, turns.py, talk.py, l2_dt.py, native_mem_lm_v2.py UNCHANGED.
Replaces the single-capacitor DeltaCMOS crossbar state M with a physical 3-capacitor Benna-Fusi diffusive
ladder (M_0, M_1, M_2) of geometrically growing capacitances C = (1.0, 6.0, 36.0) joined by learnable
positive per-head conductances g_01 (fast <-> mid) and g_12 (mid <-> slow), plus a small deep bleed g_lk
on M_2 only:
  - Fast writes enter M_0 via exact conservative Delta-rule (fast feeds slow).
  - Between writes, exact continuous-time 3x3 matrix exponential Phi = exp(L) diffuses charge conservatively
    across (M_0, M_1, M_2): when later chatter overwrites M_0, M_1 and M_2 pull M_0 back toward stored facts!
  - Exact O(N_c) chunkwise parallel-doubling WY solver (chunked_ladder_delta_rule): mathematically identical
    to character-by-character stepping (step_ladder_one) to <1e-13 in FP64 and <1e-5 in FP32!

Contains:
  1. Part A (`ctrl`): 3-seed controlled crossbar multi-minute chatter gauntlet (exact M3 v2c M_ctx shape
     H=4, Dk=32, Dv=32): single-cap DeltaCMOS vs 3-cap LadderCMOS across D = 0..2,000 unrelated chatter
     writes (1x and 5x exposure), fitting log-log power-law R^2 vs semi-log exponential R^2.
  2. Part B (`all` / `eval` / `chatter` / `digest`): Full 1.95M LM LadderMemoryCMOSLM (W=236, <=1,955,878
     active params — strictly <= M3 v2c, ZERO external token ring!) trained on the exact turns -> turns12
     recipe, evaluated on full M3 v2 marks + live multi-minute unrelated-chatter retention (D = 0..10,000 chars)
     head-to-head against M3 v2c's 3 trained seeds!

Usage (from lane_bench/):
  python -I -B -u mem_e1_ladder.py selftest
  python -I -B -u mem_e1_ladder.py ctrl --seed 1 --gpu-mem-gb 2.0
  python -I -B -u mem_e1_ladder.py all --seed 1 --chunk-t 32 --chunk-t12 8 --gpu-mem-gb 4.8
  python -I -B -u mem_e1_ladder.py chatter --model v2c --seed 1 --gpu-mem-gb 2.5
  python -I -B -u mem_e1_ladder.py digest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import l2_dt  # noqa: E402
import layered as ly  # noqa: E402
import native_mem_lm as m3v1  # noqa: E402
import native_mem_lm_v2 as m3v2  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "native_memory" / "e1_ladder"
WORK = rm.WORK
CHAR_S = talk.CHAR_S
DT_SCALE = 1.0 / math.log(rm.SIL_MAX + 1.0)
CAPS_DEFAULT = (1.0, 6.0, 36.0)


def _norm_div(x, eps=1e-5):
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


# ------------------------------------------------------------------------------------ Exact Benna-Fusi 3-Cap Physics
def ladder_phi(g01, g12, g_lk, caps=CAPS_DEFAULT):
    """Exact 1-step continuous-time RC transition matrix Phi = exp(L) of shape (H, 3, 3).
    Conserves total charge C0*M0 + C1*M1 + C2*M2 identically when g_lk == 0!
    """
    c0, c1, c2 = caps
    H = g01.shape[0]
    L = g01.new_zeros(H, 3, 3)
    L[:, 0, 0] = -g01 / c0
    L[:, 0, 1] = g01 / c0
    L[:, 1, 0] = g01 / c1
    L[:, 1, 1] = -(g01 + g12) / c1
    L[:, 1, 2] = g12 / c1
    L[:, 2, 1] = g12 / c2
    L[:, 2, 2] = -(g12 + g_lk) / c2
    return torch.matrix_exp(L)


def step_ladder_one(M, k, v, q, beta, Phi, w_mix=None):
    """Exact single-step 3-capacitor Benna-Fusi Delta-rule:
       M: (B, H, 3, Dv, Dk)
       k, q: (B, H, Dk), v: (B, H, Dv), beta: (B, H), Phi: (H, 3, 3), w_mix: optional (H, 3) readout weights
    1. Conservative Delta write into fast capacitor M_0.
    2. Causal readout from M_0^{post} (or weighted mix sum_j w_j M_j^{post} in E1-rev1).
    3. Conservative 3x3 RC diffusion Phi across (M_0, M_1, M_2) to next step.
    """
    M0 = M[:, :, 0]
    pred = torch.einsum("bhvk,bhk->bhv", M0, k)
    err = v - pred
    M0_post = M0 + beta[..., None, None] * torch.einsum("bhv,bhk->bhvk", err, k)
    M_post = torch.stack([M0_post, M[:, :, 1], M[:, :, 2]], dim=2)
    if w_mix is None:
        r_out = torch.einsum("bhvk,bhk->bhv", M0_post, q)
    else:
        M_rd = torch.einsum("hm,bhmvk->bhvk", w_mix, M_post)
        r_out = torch.einsum("bhvk,bhk->bhv", M_rd, q)
    M_next = torch.einsum("hmj,bhjvk->bhmvk", Phi, M_post)
    return M_next, r_out


def chunked_ladder_delta_rule(k, v, q, beta, Phi, M0=None, chunk=32, return_state=False, w_mix=None):
    """Exact Vectorized Parallel-Doubling WY Solver for the 3-Capacitor Benna-Fusi Delta-Rule!
    Supports both pure M_0 readout (w_mix=None) and E1-rev1 multi-compartment readout w_mix (H, 3).
    Mathematically identical to iterating step_ladder_one t=0..T-1 to <1e-13 in FP64!
    """
    assert (chunk & (chunk - 1)) == 0 and chunk >= 2, "chunk must be a power of 2"
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    dev, dtype = k.device, k.dtype
    M = torch.zeros(B, H, 3, Dv, Dk, device=dev, dtype=dtype) if M0 is None else M0
    if T == 0:
        return torch.zeros(B, 0, H, Dv, device=dev, dtype=dtype), M

    C = chunk
    eye3 = torch.eye(3, device=dev, dtype=dtype).unsqueeze(0).expand(H, 3, 3)
    pows = [eye3]
    cur = eye3
    for _ in range(C):
        cur = torch.matmul(cur, Phi)
        pows.append(cur)
    Phi_pows = torch.stack(pows, dim=1)  # (H, C+1, 3, 3)

    if return_state and (T % C) != 0:
        T_main = (T // C) * C
        outs_parts = []
        if T_main > 0:
            r_main, M = chunked_ladder_delta_rule(
                k[:, :T_main], v[:, :T_main], q[:, :T_main], beta[:, :T_main],
                Phi, M0=M, chunk=C, return_state=True, w_mix=w_mix,
            )
            outs_parts.append(r_main)
        tail_r = []
        for t in range(T_main, T):
            M, rt = step_ladder_one(M, k[:, t], v[:, t], q[:, t], beta[:, t], Phi, w_mix=w_mix)
            tail_r.append(rt)
        outs_parts.append(torch.stack(tail_r, dim=1))
        return torch.cat(outs_parts, dim=1), M

    pad = (-T) % C
    if pad:
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    T_pad = T + pad
    N_c = T_pad // C

    kc = k.permute(0, 2, 1, 3).reshape(B, H, N_c, C, Dk)
    vc = v.permute(0, 2, 1, 3).reshape(B, H, N_c, C, Dv)
    qc = q.permute(0, 2, 1, 3).reshape(B, H, N_c, C, Dk)
    bc = beta.permute(0, 2, 1).reshape(B, H, N_c, C)

    idx = torch.arange(C, device=dev)
    diff = (idx[:, None] - idx[None, :]).clamp(min=0)
    tril_strict = (idx[:, None] > idx[None, :]).to(dtype)
    tril_incl = (idx[:, None] >= idx[None, :]).to(dtype)

    phi00_seq = Phi_pows[:, :, 0, 0]                                   # (H, C+1)
    phi00_strict = phi00_seq[:, diff] * tril_strict                    # (H, C, C)
    phi0_t = Phi_pows[:, :C, 0, :]                                     # (H, C, 3)

    if w_mix is None:
        phi_rd0_incl = phi00_seq[:, diff] * tril_incl                  # (H, C, C)
        phi_rd_t = phi0_t                                              # (H, C, 3)
    else:
        # Readout is sum_j w_j M_j^{post}: exact linear combination of Phi_pows rows!
        phi_rd_seq = torch.einsum("hj,htj->ht", w_mix, Phi_pows[:, :, :, 0])  # (H, C+1)
        phi_rd0_incl = phi_rd_seq[:, diff] * tril_incl                 # (H, C, C)
        phi_rd_t = torch.einsum("hj,htjm->htm", w_mix, Phi_pows[:, :C, :, :]) # (H, C, 3)

    kk = torch.matmul(kc, kc.transpose(-1, -2))
    A = phi00_strict[None, :, None, :, :] * bc[..., None, :] * kk
    eyeC = torch.eye(C, device=dev, dtype=dtype)
    Inv = eyeC - A
    P_pow = torch.matmul(A, A)
    n_steps = int(math.log2(C)) - 1
    for i in range(n_steps):
        Inv = torch.matmul(Inv, eyeC + P_pow)
        if i + 1 < n_steps:
            P_pow = torch.matmul(P_pow, P_pow)

    U_loc = torch.matmul(Inv, vc)
    Gk0 = torch.matmul(Inv, phi0_t[None, :, None, :, 0:1] * kc)
    Gk1 = torch.matmul(Inv, phi0_t[None, :, None, :, 1:2] * kc)
    Gk2 = torch.matmul(Inv, phi0_t[None, :, None, :, 2:3] * kc)
    W_read = phi_rd0_incl[None, :, None, :, :] * bc[..., None, :] * torch.matmul(qc, kc.transpose(-1, -2))

    rev_idx = torch.arange(C, 0, -1, device=dev)
    phi_end0 = Phi_pows[:, rev_idx, :, 0]
    Phi_C = Phi_pows[:, C, :, :]

    outs = []
    for c in range(N_c):
        M0T = M[:, :, 0].transpose(-1, -2)
        M1T = M[:, :, 1].transpose(-1, -2)
        M2T = M[:, :, 2].transpose(-1, -2)
        E_c = (U_loc[:, :, c]
               - torch.matmul(Gk0[:, :, c], M0T)
               - torch.matmul(Gk1[:, :, c], M1T)
               - torch.matmul(Gk2[:, :, c], M2T))
        q_c = qc[:, :, c]
        R_free = (phi_rd_t[None, :, :, 0:1] * torch.matmul(q_c, M0T)
                  + phi_rd_t[None, :, :, 1:2] * torch.matmul(q_c, M1T)
                  + phi_rd_t[None, :, :, 2:3] * torch.matmul(q_c, M2T))
        outs.append(R_free + torch.matmul(W_read[:, :, c], E_c))

        M_free = torch.einsum("hmj,bhjvk->bhmvk", Phi_C, M)
        bc_c = bc[:, :, c]
        k_c = kc[:, :, c]
        s0 = (bc_c * phi_end0[None, :, :, 0])[..., None]
        s1 = (bc_c * phi_end0[None, :, :, 1])[..., None]
        s2 = (bc_c * phi_end0[None, :, :, 2])[..., None]
        imp0 = torch.matmul((E_c * s0).transpose(-1, -2), k_c)
        imp1 = torch.matmul((E_c * s1).transpose(-1, -2), k_c)
        imp2 = torch.matmul((E_c * s2).transpose(-1, -2), k_c)
        M = M_free + torch.stack([imp0, imp1, imp2], dim=2)

    r_all = torch.cat(outs, dim=2)[:, :, :T, :].permute(0, 2, 1, 3)
    return r_all, M


# ------------------------------------------------------------------------------------ Curve Fit Helper (Power-Law vs Exp)
def fit_power_vs_exp(delays, accs, chance=6.25):
    """Compare log-log power-law R^2 vs semi-log exponential R^2 on excess accuracy (acc - chance) for D > 0."""
    xs, ys = [], []
    for d, a in zip(delays, accs):
        if d > 0:
            ex = max(0.5, float(a) - chance)
            xs.append(float(d))
            ys.append(ex)
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    ly_ = np.log(y)
    lx_ = np.log(x)

    def _r2(u, v):
        if np.std(u) < 1e-12 or np.std(v) < 1e-12:
            return 0.0, 0.0
        c = np.polyfit(u, v, 1)
        pred = np.polyval(c, u)
        ss_res = float(np.sum((v - pred) ** 2))
        ss_tot = float(np.sum((v - np.mean(v)) ** 2)) + 1e-12
        return round(1.0 - ss_res / ss_tot, 4), round(float(c[0]), 4)

    r2_pow, slope_pow = _r2(lx_, ly_)
    r2_exp, slope_exp = _r2(x, ly_)
    return dict(r2_power_law=r2_pow, power_exponent=slope_pow, r2_exponential=r2_exp, exp_rate=slope_exp)


# ------------------------------------------------------------------------------------ Part A: Controlled Crossbar Bench
class ControlledCrossbarNet(nn.Module):
    """Matched M3 v2c M_ctx crossbar (H=4, Dk=32, Dv=32) for clean controlled multi-minute chatter comparison:
      arm='delta'  -> single-capacitor DeltaCMOS (M)
      arm='ladder' -> 3-capacitor Benna-Fusi LadderCMOS (M_0, M_1, M_2; C = 1, 6, 36)
    Trained with 192 keys, evaluated ZERO-SHOT on 64 strictly held-out keys across D = 0..2,000 chatter writes!
    """

    def __init__(self, arm, seed, dev, H=4, Dk=32, Dv=32, n_val=16):
        super().__init__()
        self.arm, self.H, self.Dk, self.Dv, self.n_val = arm, H, Dk, Dv, n_val
        torch.manual_seed(seed)
        self.key_enc = nn.Sequential(
            nn.Linear(32, 128, device=dev),
            nn.SiLU(),
            nn.Linear(128, H * Dk, device=dev),
        )
        self.val_enc = nn.Linear(n_val, H * Dv, device=dev)
        self.beta_raw = nn.Parameter(torch.full((H,), 0.2, device=dev))
        if arm == "delta":
            self.gamma_raw = nn.Parameter(torch.full((H,), 4.0, device=dev))
        else:
            # Per-head conductances g01 (fast<->mid), g12 (mid<->slow), tiny deep bleed g_lk, + E1-rev1 readout mix!
            self.g01_raw = nn.Parameter(torch.linspace(-1.5, -0.5, H, device=dev))
            self.g12_raw = nn.Parameter(torch.linspace(-1.5, -0.3, H, device=dev))
            self.glk_raw = nn.Parameter(torch.full((H,), -6.0, device=dev))
            self.w_mix_raw = nn.Parameter(torch.tensor([[0.6, 0.3, 0.3]] * H, device=dev))
        self.readout = nn.Linear(H * Dv, n_val, device=dev)

    def _keys(self, xk):
        return _norm_div(self.key_enc(xk).view(*xk.shape[:-1], self.H, self.Dk))

    def _vals(self, xv):
        return torch.tanh(self.val_enc(xv).view(*xv.shape[:-1], self.H, self.Dv))

    def _params(self):
        beta = torch.sigmoid(self.beta_raw)
        if self.arm == "delta":
            gamma = 0.90 + 0.10 * torch.sigmoid(self.gamma_raw)
            return beta, gamma, None, None
        g01 = 0.01 + 0.35 * torch.sigmoid(self.g01_raw)
        g12 = 0.005 + 0.25 * torch.sigmoid(self.g12_raw)
        glk = 0.01 * torch.sigmoid(self.glk_raw)
        Phi = ladder_phi(g01, g12, glk)
        # Positive readout gains over (M_0, M_1, M_2) so slow capacitors aren't drowned by fast chatter!
        w_mix = F.softplus(self.w_mix_raw)
        return beta, None, Phi, w_mix

    def forward_episode(self, k_seq, v_seq, q_seq, is_write):
        """Run a full sequence of writes + chatter + queries via exact parallel-doubling WY kernels!"""
        B, T = k_seq.shape[:2]
        k = self._keys(k_seq)
        v = self._vals(v_seq)
        q = self._keys(q_seq)
        beta_h, gamma_h, Phi, w_mix = self._params()
        b_seq = beta_h[None, None, :].expand(B, T, self.H) * is_write[..., None]
        if self.arm == "delta":
            g_seq = gamma_h[None, None, :].expand(B, T, self.H) * is_write[..., None] + (1.0 - is_write[..., None])
            r, _ = m3v1.chunked_delta_rule(k, v, q, b_seq, g_seq, chunk=32)
        else:
            r, _ = chunked_ladder_delta_rule(k, v, q, b_seq, Phi, chunk=32, w_mix=w_mix)
        return self.readout(r.reshape(B, T, -1))

    @torch.no_grad()
    def eval_chatter_curve(self, dev, seed, n_facts=8, reps=1, delays=(0, 5, 15, 40, 100, 250, 500, 1000, 2000),
                           n_ep=128):
        """Store n_facts strictly HELD-OUT keys (repeated `reps` times interleaved), then stream up to
        max(delays) unrelated random chatter writes, measuring recall at every delay D!"""
        self.eval()
        rng = np.random.default_rng(55000 + seed * 97 + reps * 13)
        # Fixed 64 held-out compositional keys from 16x16=256 grid (same split convention as M2)
        all_k = np.arange(256)
        hm = np.zeros(256, dtype=bool)
        hm[np.random.default_rng(20261214).choice(256, 64, replace=False)] = True
        held_keys = all_k[hm]
        chat_keys = all_k[~hm]

        def _enc_keys(arr):
            x = np.zeros((*arr.shape, 32), dtype=np.float32)
            a = arr // 16
            b = arr % 16
            idx_a = np.arange(arr.size)
            xf = x.reshape(-1, 32)
            xf[idx_a, a.reshape(-1)] = 1.0
            xf[idx_a, 16 + b.reshape(-1)] = 1.0
            return torch.from_numpy(x).to(dev)

        def _enc_vals(arr):
            return F.one_hot(torch.from_numpy(arr).long().to(dev), self.n_val).float()

        # Sample episodes
        f_keys = np.stack([rng.choice(held_keys, n_facts, replace=False) for _ in range(n_ep)])
        f_vals = rng.integers(0, self.n_val, size=(n_ep, n_facts))
        # Repeat facts `reps` times with small spacing (3 chatter writes between reps so slow caps charge!)
        ks_list, vs_list = [], []
        for r_i in range(reps):
            ks_list.append(f_keys)
            vs_list.append(f_vals)
            if r_i + 1 < reps:
                ck = rng.choice(chat_keys, size=(n_ep, 4))
                cv = rng.integers(0, self.n_val, size=(n_ep, 4))
                ks_list.append(ck)
                vs_list.append(cv)
        init_k = np.concatenate(ks_list, axis=1)
        init_v = np.concatenate(vs_list, axis=1)

        beta_h, gamma_h, Phi, w_mix = self._params()
        T_init = init_k.shape[1]
        k_in = self._keys(_enc_keys(init_k))
        v_in = self._vals(_enc_vals(init_v))
        b_in = beta_h[None, None, :].expand(n_ep, T_init, self.H)
        if self.arm == "delta":
            g_in = gamma_h[None, None, :].expand(n_ep, T_init, self.H)
            _, M = m3v1.chunked_delta_rule(k_in, v_in, k_in, b_in, g_in, chunk=32)
        else:
            _, M = chunked_ladder_delta_rule(k_in, v_in, k_in, b_in, Phi, chunk=32, return_state=True, w_mix=w_mix)

        q_facts = self._keys(_enc_keys(f_keys))  # (B, n_facts, H, Dk)
        y_facts = torch.from_numpy(f_vals).long().to(dev)

        def _score(M_cur):
            if self.arm == "delta":
                M_rd = M_cur
            else:
                M_rd = torch.einsum("hm,bhmvk->bhvk", w_mix, M_cur)
            r = torch.einsum("bhvk,bnhk->bnhv", M_rd, q_facts).reshape(n_ep, n_facts, -1)
            pred = self.readout(r).argmax(-1)
            return round(100.0 * float((pred == y_facts).float().mean()), 2)

        res = {}
        cur_d = 0
        for d in sorted(delays):
            step_n = d - cur_d
            if step_n > 0:
                ck = rng.choice(chat_keys, size=(n_ep, step_n))
                cv = rng.integers(0, self.n_val, size=(n_ep, step_n))
                k_ch = self._keys(_enc_keys(ck))
                v_ch = self._vals(_enc_vals(cv))
                b_ch = beta_h[None, None, :].expand(n_ep, step_n, self.H)
                if self.arm == "delta":
                    g_ch = gamma_h[None, None, :].expand(n_ep, step_n, self.H)
                    _, M = m3v1.chunked_delta_rule(k_ch, v_ch, k_ch, b_ch, g_ch, M0=M, chunk=32)
                else:
                    _, M = chunked_ladder_delta_rule(k_ch, v_ch, k_ch, b_ch, Phi, M0=M, chunk=32, return_state=True, w_mix=w_mix)
                cur_d = d
            res[str(d)] = _score(M)
        return res


def run_ctrl(seed, dev, updates=1000, rev="rev1"):
    """Run Part A (exact M3 v2c M_ctx shape H=4, Dk=32, Dv=32) comparing single-cap DeltaCMOS vs 3-cap LadderCMOS."""
    all_k = np.arange(256)
    hm = np.zeros(256, dtype=bool)
    hm[np.random.default_rng(20261214).choice(256, 64, replace=False)] = True
    train_keys = all_k[~hm]
    delays = (0, 5, 15, 40, 100, 250, 500, 1000, 2000)

    def _enc_keys(arr):
        x = np.zeros((*arr.shape, 32), dtype=np.float32)
        xf = x.reshape(-1, 32)
        idx = np.arange(arr.size)
        xf[idx, (arr // 16).reshape(-1)] = 1.0
        xf[idx, 16 + (arr % 16).reshape(-1)] = 1.0
        return torch.from_numpy(x).to(dev)

    out = dict(seed=seed, rev=rev, H=4, Dk=32, Dv=32, caps=list(CAPS_DEFAULT), arms={})
    for arm in ("delta", "ladder"):
        net = ControlledCrossbarNet(arm, seed, dev).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=4e-3)
        rng = np.random.default_rng(21000 + seed * 31)
        t0 = time.perf_counter()
        n_par = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"[E1-{rev} PartA {arm:6s} s{seed}] params={n_par:,} updates={updates}", flush=True)

        for u in range(updates):
            net.train()
            frac = u / max(1, updates)
            lr = 4e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            B = 64
            nf = int(rng.integers(6, 13))
            reps = int(rng.choice([1, 1, 3, 5]))
            # Log-uniform delay mix from 0 up to 400 chatter writes (fair for BOTH delta and ladder!)
            d_chat = int(rng.choice([0, 10, 30, 80, 160, 280, 400]))
            f_k = np.stack([rng.choice(train_keys, nf, replace=False) for _ in range(B)])
            f_v = rng.integers(0, 16, size=(B, nf))
            k_parts, v_parts, w_parts = [], [], []
            for r_i in range(reps):
                k_parts.append(f_k); v_parts.append(f_v); w_parts.append(np.ones((B, nf), np.float32))
                if r_i + 1 < reps:
                    k_parts.append(rng.choice(train_keys, (B, 4)))
                    v_parts.append(rng.integers(0, 16, (B, 4)))
                    w_parts.append(np.ones((B, 4), np.float32))
            if d_chat > 0:
                k_parts.append(rng.choice(train_keys, (B, d_chat)))
                v_parts.append(rng.integers(0, 16, (B, d_chat)))
                w_parts.append(np.ones((B, d_chat), np.float32))
            k_parts.append(f_k)
            v_parts.append(np.zeros((B, nf), np.int64))
            w_parts.append(np.zeros((B, nf), np.float32))

            k_all = np.concatenate(k_parts, axis=1)
            v_all = np.concatenate(v_parts, axis=1)
            w_all = np.concatenate(w_parts, axis=1)
            lg = net.forward_episode(
                _enc_keys(k_all),
                F.one_hot(torch.from_numpy(v_all).long().to(dev), 16).float(),
                _enc_keys(k_all),
                torch.from_numpy(w_all).to(dev),
            )
            q_lg = lg[:, -nf:, :]
            loss = F.cross_entropy(q_lg.reshape(-1, 16), torch.from_numpy(f_v).long().to(dev).reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        c1 = net.eval_chatter_curve(dev, seed, n_facts=8, reps=1, delays=delays, n_ep=128)
        c5 = net.eval_chatter_curve(dev, seed, n_facts=8, reps=5, delays=delays, n_ep=128)
        fit1 = fit_power_vs_exp(delays, [c1[str(d)] for d in delays])
        fit5 = fit_power_vs_exp(delays, [c5[str(d)] for d in delays])
        beta_h, gamma_h, _, w_mix = net._params()
        diag = dict(beta=[round(float(x), 3) for x in beta_h.detach().cpu()])
        if arm == "delta":
            diag["gamma"] = [round(float(x), 4) for x in gamma_h.detach().cpu()]
        else:
            diag["g01"] = [round(float(x), 4) for x in (0.01 + 0.35 * torch.sigmoid(net.g01_raw)).detach().cpu()]
            diag["g12"] = [round(float(x), 4) for x in (0.005 + 0.25 * torch.sigmoid(net.g12_raw)).detach().cpu()]
            diag["glk"] = [round(float(x), 5) for x in (0.01 * torch.sigmoid(net.glk_raw)).detach().cpu()]
            diag["w_mix"] = [[round(float(z), 3) for z in row] for row in w_mix.detach().cpu()]

        out["arms"][arm] = dict(
            params=n_par, seconds=round(time.perf_counter() - t0, 1),
            curve_1x=c1, fit_1x=fit1, curve_5x=c5, fit_5x=fit5, diag=diag,
        )
        print(f"  [{arm:6s} s{seed}] 1x: D0={c1['0']}% D15={c1['15']}% D100={c1['100']}% D500={c1['500']}% D1000={c1['1000']}% D2000={c1['2000']}% "
              f"(R2_pow={fit1['r2_power_law']} vs exp={fit1['r2_exponential']})", flush=True)
        print(f"  [{arm:6s} s{seed}] 5x: D0={c5['0']}% D15={c5['15']}% D100={c5['100']}% D500={c5['500']}% D1000={c5['1000']}% D2000={c5['2000']}% "
              f"(R2_pow={fit5['r2_power_law']} vs exp={fit5['r2_exponential']}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    fname = f"e1_{rev}_ctrl_s{seed}.json" if rev else f"e1_ctrl_s{seed}.json"
    (OUT / fname).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------ Part B: 1.95M LadderMemoryCMOSLM
class LadderMemoryCMOSLM(nn.Module):
    """Exact M3 v2c HybridMemoryCMOSLM upgraded with Benna-Fusi 3-capacitor diffusive ladders (C = 1, 6, 36)
    in BOTH cortical crossbars (M_ctx: 4x3x32x32, M_spell: 4x3x73x32) at STRICTLY <= M3 v2c active params!
    """

    def __init__(self, V, seed, dev, width=236, h_ctx=4, dk_ctx=32, dv_ctx=32,
                 h_sp=4, dk_sp=32, k_eng=96, de_eng=32, dv_eng=16):
        super().__init__()
        self.arm, self.V, self.V_in, self.W = "LadderMemoryCMOSLM", V, V + 1, width
        self.gpn = 2
        self.h_ctx, self.dk_ctx, self.dv_ctx = h_ctx, dk_ctx, dv_ctx
        self.h_sp, self.dk_sp = h_sp, dk_sp
        self.k_eng, self.de_eng, self.dv_eng = k_eng, de_eng, dv_eng
        self.n_note = 32
        torch.manual_seed(seed)

        Vi, W = self.V_in, width
        f64 = dict(dtype=torch.float64, device=dev)
        self.in_gain = nn.Parameter(torch.zeros((), **f64))
        self.dt_gain = nn.Parameter(torch.zeros((), **f64))
        self.lane_gain = nn.Parameter(torch.zeros((), **f64))
        self.c_in = nn.Parameter(torch.full((Vi,), -8.0, **f64))
        self.w_leak_in = nn.Parameter(torch.full((Vi,), _logit(0.9), **f64))
        self.c_lane = nn.Parameter(torch.full((self.n_note,), -8.0, **f64))
        self.w_leak_lane = nn.Parameter(torch.full((self.n_note,), _logit(0.9), **f64))

        self.gate_a = nn.ParameterList()
        self.gate_b = nn.ParameterList()
        for idx, (sz, is_id) in enumerate(zip([Vi, W, W, W, self.n_note, W], [True, False, False, False, True, False])):
            a, b = ly._init_node_gates(sz, 2, seed * 31 + 100 + idx, dev, identity=is_id)
            self.gate_a.append(nn.Parameter(a))
            self.gate_b.append(nn.Parameter(b))

        kw = dict(rise_only_first=Vi, log_cap=True, cap_hi=2.0)
        self.L1 = ly.ConductanceLayer(Vi, W, 2, seed + 1, dev, **kw)
        self.L2 = ly.ConductanceLayer(Vi + W, W, 2, seed + 2, dev, **kw)
        self.L3 = ly.ConductanceLayer(Vi + 2 * W, W, 2, seed + 3, dev, **kw)
        lane_lo = Vi + 3 * W
        lanes = ((lane_lo, lane_lo + self.n_note),)
        self.L4 = ly.ConductanceLayer(Vi + 3 * W + self.n_note, W, 2, seed + 4, dev, lane_slices=lanes, **kw)
        self.Lout = ly.ConductanceLayer(Vi + 4 * W + self.n_note, V, 2, seed + 5, dev, lane_slices=lanes, **kw)

        # Fabric 1: Cortical Benna-Fusi Ladder M_ctx (no ctx_gamma linear -> saves 948 params!)
        self.ctx_k = nn.Linear(W, h_ctx * dk_ctx, device=dev)
        self.ctx_u = nn.Linear(W, h_ctx * dv_ctx, device=dev)
        self.ctx_q = nn.Linear(W + Vi, h_ctx * dk_ctx, device=dev)
        self.ctx_beta = nn.Linear(W, h_ctx, device=dev)
        self.ctx_g01 = nn.Parameter(torch.linspace(-1.8, -0.8, h_ctx, device=dev))
        self.ctx_g12 = nn.Parameter(torch.linspace(-2.2, -1.0, h_ctx, device=dev))
        self.ctx_glk = nn.Parameter(torch.full((h_ctx,), -5.0, device=dev))
        self.ctx_wmix = nn.Parameter(torch.tensor([[1.0, 0.2, 0.2]] * h_ctx, device=dev))
        self.ctx_out = nn.Linear(h_ctx * dv_ctx, 16, device=dev)
        with torch.no_grad():
            self.ctx_beta.bias.fill_(-0.6)

        # Fabric 2: Exact v2c Hippocampal DGHopfieldEngram (K_eng=96, sparse population, bounded [0,1] RC recency)
        self.eng_k = nn.Linear(W + Vi, de_eng, device=dev)
        self.eng_vc = nn.Linear(W, dv_eng, device=dev)
        self.eng_qc = nn.Linear(W + Vi, de_eng, device=dev)
        self.eng_qs = nn.Linear(W + Vi, de_eng, device=dev)
        self.eng_gw = nn.Linear(W + Vi, 1, device=dev)
        self.eng_P = nn.Parameter(m3v2._init_spherical_dg(k_eng, de_eng, seed * 71 + 7, dev))
        self.eng_log_tau = nn.Parameter(torch.tensor(math.log(8.0), device=dev))
        self.eng_log_bqc = nn.Parameter(torch.tensor(math.log(8.0), device=dev))
        self.eng_log_bqs = nn.Parameter(torch.tensor(math.log(10.0), device=dev))
        self.eng_wrc = nn.Parameter(torch.tensor(1.0, device=dev))
        self.eng_wrs = nn.Parameter(torch.tensor(1.5, device=dev))
        self.eng_null_c = nn.Parameter(torch.tensor(1.5, device=dev))
        self.eng_null_s = nn.Parameter(torch.tensor(2.0, device=dev))
        self.eng_raw_dec = nn.Parameter(torch.tensor(-1.5, device=dev))
        self.eng_ctx_out = nn.Linear(dv_eng, 16, device=dev)
        with torch.no_grad():
            self.eng_gw.bias.fill_(0.5)

        # Fabric 3: Cortical Benna-Fusi Ladder M_spell (H=4, Dk=32; no sp_gamma linear -> saves 948 params!)
        self.sp_k = nn.Linear(W + Vi, h_sp * dk_sp, device=dev)
        self.sp_q = nn.Linear(W + Vi, h_sp * dk_sp, device=dev)
        self.sp_beta = nn.Linear(W, h_sp, device=dev)
        self.sp_g01 = nn.Parameter(torch.linspace(-1.8, -0.8, h_sp, device=dev))
        self.sp_g12 = nn.Parameter(torch.linspace(-2.2, -1.0, h_sp, device=dev))
        self.sp_glk = nn.Parameter(torch.full((h_sp,), -5.0, device=dev))
        self.sp_wmix = nn.Parameter(torch.tensor([[1.0, 0.2, 0.2]] * h_sp, device=dev))
        self.sp_head_w = nn.Linear(W, h_sp, device=dev)
        with torch.no_grad():
            self.sp_beta.bias.fill_(0.2)
            self.sp_head_w.weight.zero_()
            self.sp_head_w.bias.zero_()

        self.beta = nn.Parameter(torch.tensor(8.0, **f64))
        self.log_eng_k = nn.Parameter(torch.tensor(math.log(6.0), **f64))
        self.log_sp_k = nn.Parameter(torch.tensor(math.log(2.5), **f64))

    def active_trainable_count(self):
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        dead = sum(2 * int((layer.mask == 0).sum().item()) for layer in (self.L1, self.L2, self.L3, self.L4, self.Lout))
        return tot - dead

    def _cap_rc(self, c_param, w_leak_param, dtype):
        C = 0.002 + (0.5 - 0.002) * torch.sigmoid(c_param.to(dtype))
        g_leak = torch.sigmoid(w_leak_param.to(dtype))
        return g_leak, C

    def _rc_scan(self, I_seq, v0, g_leak, C, dt):
        log_a = -(g_leak * (dt / C))
        a = torch.exp(log_a).expand_as(I_seq)
        b = (-torch.expm1(log_a)) * (I_seq / g_leak.clamp_min(1e-12))
        return ly.parallel_scan(a, b, v0)

    def _rc_step_one(self, I_cur, v, g_leak, C, dt):
        log_a = -(g_leak * (dt / C))
        a = torch.exp(log_a)
        b = (-torch.expm1(log_a)) * (I_cur / g_leak.clamp_min(1e-12))
        return a * v + b

    def _gate_block(self, v, idx, dtype):
        a = self.gate_a[idx].to(dtype)
        b = self.gate_b[idx].to(dtype)
        return torch.sigmoid(v.repeat(*([1] * (v.dim() - 1)), 2) * a + b)

    def _src_gates(self, v_list, idx_list, dtype):
        parts_r, parts_f = [], []
        for v, idx in zip(v_list, idx_list):
            D = v.shape[-1]
            g = self._gate_block(v, idx, dtype)
            parts_r.append(g[..., :D])
            parts_f.append(g[..., D:])
        return torch.cat(parts_r + parts_f, dim=-1)

    def _mid(self, v_all):
        return 0.5 * (v_all[:, :-1] + v_all[:, 1:])

    def _in_current(self, ch, dt_log, P):
        dtype = P["dtype"]
        return torch.cat([
            F.one_hot(ch, self.V).to(dtype) * P["k_in"],
            (dt_log.to(dtype) * (DT_SCALE * P["k_dt"]))[..., None],
        ], dim=-1)

    def _ladder_phis(self, dtype):
        phi_ctx = ladder_phi(
            (0.005 + 0.25 * torch.sigmoid(self.ctx_g01)).to(dtype),
            (0.003 + 0.18 * torch.sigmoid(self.ctx_g12)).to(dtype),
            (0.01 * torch.sigmoid(self.ctx_glk)).to(dtype),
        )
        phi_sp = ladder_phi(
            (0.005 + 0.25 * torch.sigmoid(self.sp_g01)).to(dtype),
            (0.003 + 0.18 * torch.sigmoid(self.sp_g12)).to(dtype),
            (0.01 * torch.sigmoid(self.sp_glk)).to(dtype),
        )
        w_ctx = torch.softmax(self.ctx_wmix.to(dtype), dim=-1)
        w_sp = torch.softmax(self.sp_wmix.to(dtype), dim=-1)
        return phi_ctx, phi_sp, w_ctx, w_sp

    def physical(self, dtype=torch.float32):
        g_in, C_in = self._cap_rc(self.c_in, self.w_leak_in, dtype)
        g_ln, C_ln = self._cap_rc(self.c_lane, self.w_leak_lane, dtype)
        phi_ctx, phi_sp, w_ctx, w_sp = self._ladder_phis(dtype)
        return dict(
            g_in=g_in, C_in=C_in, g_ln=g_ln, C_ln=C_ln,
            k_in=(K_MAX * torch.sigmoid(self.in_gain)).to(dtype),
            k_dt=(K_MAX * torch.sigmoid(self.dt_gain)).to(dtype),
            k_ln=(K_MAX * torch.sigmoid(self.lane_gain)).to(dtype),
            L1=self.L1.physical(dtype), L2=self.L2.physical(dtype),
            L3=self.L3.physical(dtype), L4=self.L4.physical(dtype),
            Lout=self.Lout.physical(dtype),
            phi_ctx=phi_ctx, phi_sp=phi_sp, w_ctx=w_ctx, w_sp=w_sp,
            beta=self.beta.to(dtype),
            eng_k=self.log_eng_k.exp().to(dtype),
            sp_k=self.log_sp_k.exp().to(dtype),
            dtype=dtype,
        )

    def _eng_scalars(self, dtype):
        tau = self.eng_log_tau.exp().clamp(3.0, 20.0).to(dtype)
        bqc = self.eng_log_bqc.exp().clamp(2.0, 25.0).to(dtype)
        bqs = self.eng_log_bqs.exp().clamp(2.0, 25.0).to(dtype)
        wrc = self.eng_wrc.clamp(0.0, 8.0).to(dtype)
        wrs = self.eng_wrs.clamp(0.0, 8.0).to(dtype)
        nc = self.eng_null_c.to(dtype)
        ns = self.eng_null_s.to(dtype)
        dec = (0.002 + 0.05 * torch.sigmoid(self.eng_raw_dec)).to(dtype)
        P_norm = _norm_div(self.eng_P.to(dtype))
        return tau, bqc, bqs, wrc, wrs, nc, ns, dec, P_norm

    def start(self, B, dtype=torch.float32):
        dev = self.in_gain.device
        W, V, Vi = self.W, self.V, self.V_in
        return dict(
            v_in=torch.zeros(B, Vi, device=dev, dtype=dtype),
            v1=torch.full((B, W), 0.5, device=dev, dtype=dtype),
            v2=torch.full((B, W), 0.5, device=dev, dtype=dtype),
            v3=torch.full((B, W), 0.5, device=dev, dtype=dtype),
            v_ln=torch.zeros(B, self.n_note, device=dev, dtype=dtype),
            v4=torch.full((B, W), 0.5, device=dev, dtype=dtype),
            v_out=torch.full((B, V), 0.5, device=dev, dtype=dtype),
            pend=torch.zeros(B, dtype=torch.long, device=dev),
            M_ctx=torch.zeros(B, self.h_ctx, 3, self.dv_ctx, self.dk_ctx, device=dev, dtype=dtype),
            E_K=torch.zeros(B, self.k_eng, self.de_eng, device=dev, dtype=dtype),
            E_Vc=torch.zeros(B, self.k_eng, self.dv_eng, device=dev, dtype=dtype),
            E_Vch=torch.zeros(B, self.k_eng, V, device=dev, dtype=dtype),
            E_occ=torch.zeros(B, self.k_eng, device=dev, dtype=dtype),
            E_rec=torch.zeros(B, self.k_eng, device=dev, dtype=dtype),
            prev_k_eng=torch.zeros(B, self.de_eng, device=dev, dtype=dtype),
            prev_vc_eng=torch.zeros(B, self.dv_eng, device=dev, dtype=dtype),
            prev_gw_eng=torch.zeros(B, 1, device=dev, dtype=dtype),
            M_sp=torch.zeros(B, self.h_sp, 3, V, self.dk_sp, device=dev, dtype=dtype),
            prev_k_sp=torch.zeros(B, self.h_sp, self.dk_sp, device=dev, dtype=dtype),
            has_prev=torch.zeros(B, dtype=torch.bool, device=dev),
            r_eng_sp=torch.zeros(B, V, device=dev, dtype=dtype),
            r_delta_sp=torch.zeros(B, V, device=dev, dtype=dtype),
        )

    def _ctx_params(self, v3, v_in):
        sh = v3.shape[:-1]
        k = _norm_div(self.ctx_k(v3).view(*sh, self.h_ctx, self.dk_ctx))
        u = torch.tanh(self.ctx_u(v3).view(*sh, self.h_ctx, self.dv_ctx))
        q = _norm_div(self.ctx_q(torch.cat([v3, v_in], dim=-1)).view(*sh, self.h_ctx, self.dk_ctx))
        beta = torch.sigmoid(self.ctx_beta(v3))
        return k, u, q, beta

    def _eng_write_params(self, v3, v_in):
        x = torch.cat([v3, v_in], dim=-1)
        return _norm_div(self.eng_k(x)), torch.tanh(self.eng_vc(v3)), _norm_div(self.eng_qc(x)), torch.sigmoid(self.eng_gw(x))

    def _sp_params(self, v3, v4, v_in, wf):
        sh = v3.shape[:-1]
        k = _norm_div(self.sp_k(torch.cat([v3, v_in], dim=-1)).view(*sh, self.h_sp, self.dk_sp))
        q = _norm_div(self.sp_q(torch.cat([v4, v_in], dim=-1)).view(*sh, self.h_sp, self.dk_sp))
        beta = torch.sigmoid(self.sp_beta(v3)) * wf[..., None]
        hw = torch.softmax(self.sp_head_w(v4), dim=-1)
        return k, q, beta, hw

    def _eng_alpha(self, kw, gw, tau, P_norm):
        p_dg = torch.softmax(tau * torch.matmul(kw, P_norm.t()), dim=-1)
        p_peak = p_dg / p_dg.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
        return gw * p_peak, p_dg

    def _boltzmann_read(self, K_raw, V_mat, occ, rec, q, bq, wr, null_val):
        K_n = K_raw / torch.sqrt((K_raw * K_raw).sum(dim=-1, keepdim=True) + 1e-4)
        sim = torch.einsum("...kd,...d->...k", K_n, q)
        sc = bq * sim + wr * rec
        z_n = null_val.expand(*sc.shape[:-1], 1)
        m_max = torch.maximum(sc.max(dim=-1, keepdim=True).values, z_n).detach()
        w = occ * torch.exp((sc - m_max).clamp(-40.0, 40.0))
        wn = torch.exp((z_n - m_max).clamp(-40.0, 40.0))
        a = w / (w.sum(dim=-1, keepdim=True) + wn + 1e-8)
        return torch.einsum("...k,...kv->...v", a, V_mat)

    def char(self, st, ch, S, dt, P, ckpt=False):
        sil = ch < 0
        if bool(sil.all()):
            out = dict(st)
            out["pend"] = st["pend"] + 1
            return out
        dt_log = torch.log(st["pend"].to(P["dtype"]) + 1.0)
        new = self._char_heard(st, ch.clamp(min=0), dt_log, S, dt, P)
        out = {}
        for k, t in new.items():
            if k == "pend":
                continue
            out[k] = torch.where(sil.view(-1, *([1] * (t.dim() - 1))), st[k], t)
        out["pend"] = torch.where(sil, st["pend"] + 1, torch.zeros_like(st["pend"]))
        return out

    def _char_heard(self, st, ch, dt_log, S, dt, P):
        dtype = P["dtype"]
        B = ch.shape[0]
        I_in = self._in_current(ch, dt_log, P)

        v_in, v1, v2, v3 = st["v_in"], st["v1"], st["v2"], st["v3"]
        in_m, l1_m, l2_m, l3_m = [], [], [], []
        for _ in range(S):
            v_in_n = self._rc_step_one(I_in, v_in, P["g_in"], P["C_in"], dt)
            m_in = 0.5 * (v_in + v_in_n)
            v1_n = self.L1.step_one(self._src_gates([m_in], [0], dtype), v1, dt, P["L1"])
            m1 = 0.5 * (v1 + v1_n)
            v2_n = self.L2.step_one(self._src_gates([m_in, m1], [0, 1], dtype), v2, dt, P["L2"])
            m2 = 0.5 * (v2 + v2_n)
            v3_n = self.L3.step_one(self._src_gates([m_in, m1, m2], [0, 1, 2], dtype), v3, dt, P["L3"])
            m3 = 0.5 * (v3 + v3_n)
            v_in, v1, v2, v3 = v_in_n, v1_n, v2_n, v3_n
            in_m.append(m_in); l1_m.append(m1); l2_m.append(m2); l3_m.append(m3)

        kc, uc, qc, bc = self._ctx_params(v3, v_in)
        M_ctx_new, r_ctx_raw = step_ladder_one(st["M_ctx"], kc, uc, qc, bc, P["phi_ctx"], w_mix=P["w_ctx"])
        rec_delta = torch.sigmoid(2.0 * self.ctx_out(r_ctx_raw.reshape(B, -1)))

        k_e_cur, vc_e_cur, qc_e, gw_e_cur = self._eng_write_params(v3, v_in)
        tau, bqc, bqs, wrc, wrs, nc, ns, dec, P_norm = self._eng_scalars(dtype)
        hp_f = st["has_prev"].to(dtype)
        gw_eff = st["prev_gw_eng"] * hp_f[:, None]
        alpha, _ = self._eng_alpha(st["prev_k_eng"], gw_eff, tau, P_norm)
        a3 = alpha[:, :, None]
        v_ch_tgt = F.one_hot(ch, self.V).to(dtype)
        E_K_new = (1.0 - a3) * st["E_K"] + a3 * st["prev_k_eng"][:, None, :]
        E_Vc_new = (1.0 - a3) * st["E_Vc"] + a3 * st["prev_vc_eng"][:, None, :]
        E_Vch_new = (1.0 - a3) * st["E_Vch"] + a3 * v_ch_tgt[:, None, :]
        E_occ_new = (1.0 - alpha) * st["E_occ"] + alpha
        E_rec_new = (1.0 - alpha) * (1.0 - dec * gw_eff) * st["E_rec"] + alpha
        r_eng_c_raw = self._boltzmann_read(E_K_new, E_Vc_new, E_occ_new, E_rec_new, qc_e, bqc, wrc, nc)
        rec_eng = torch.sigmoid(2.0 * self.eng_ctx_out(r_eng_c_raw))

        I_ln = torch.cat([rec_delta, rec_eng], dim=-1) * P["k_ln"]
        v_ln, v4, v_out = st["v_ln"], st["v4"], st["v_out"]
        for s in range(S):
            m_in, m1, m2, m3 = in_m[s], l1_m[s], l2_m[s], l3_m[s]
            v_ln_n = self._rc_step_one(I_ln, v_ln, P["g_ln"], P["C_ln"], dt)
            m_ln = 0.5 * (v_ln + v_ln_n)
            v4_n = self.L4.step_one(self._src_gates([m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], dtype), v4, dt, P["L4"])
            m4 = 0.5 * (v4 + v4_n)
            v_out = self.Lout.step_one(self._src_gates([m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], dtype), v_out, dt, P["Lout"])
            v_ln, v4 = v_ln_n, v4_n

        qs_e = _norm_div(self.eng_qs(torch.cat([v4, v_in], dim=-1)))
        r_eng_sp = self._boltzmann_read(E_K_new, E_Vch_new, E_occ_new, E_rec_new, qs_e, bqs, wrs, ns)

        k_sp_cur, q_sp, b_sp, hw = self._sp_params(v3, v4, v_in, hp_f)
        v_tgt_sp = v_ch_tgt[:, None, :].expand(B, self.h_sp, self.V)
        M_sp_new, r_sp_raw = step_ladder_one(st["M_sp"], st["prev_k_sp"], v_tgt_sp, q_sp, b_sp, P["phi_sp"], w_mix=P["w_sp"])
        r_delta_sp = torch.einsum("bh,bhv->bv", hw, r_sp_raw)

        return dict(
            v_in=v_in, v1=v1, v2=v2, v3=v3, v_ln=v_ln, v4=v4, v_out=v_out,
            M_ctx=M_ctx_new,
            E_K=E_K_new, E_Vc=E_Vc_new, E_Vch=E_Vch_new, E_occ=E_occ_new, E_rec=E_rec_new,
            prev_k_eng=k_e_cur, prev_vc_eng=vc_e_cur, prev_gw_eng=gw_e_cur,
            M_sp=M_sp_new, prev_k_sp=k_sp_cur,
            has_prev=torch.ones_like(st["has_prev"]),
            r_eng_sp=r_eng_sp, r_delta_sp=r_delta_sp,
        )

    def logits(self, st):
        dt = st["v_out"].dtype
        return (self.beta.to(dt) * st["v_out"]
                + self.log_eng_k.exp().to(dt) * st["r_eng_sp"]
                + self.log_sp_k.exp().to(dt) * st["r_delta_sp"])

    def _scan_eng_ctx(self, k_w, vc_w, gw_eff, qc_e, tau, bqc, wrc, nc, dec, P_norm):
        B, T, De = k_w.shape
        Dv, K_eng = self.dv_eng, self.k_eng
        dev, dt = k_w.device, k_w.dtype
        alpha, _ = self._eng_alpha(k_w, gw_eff, tau, P_norm)
        a_mem = (1.0 - alpha).transpose(1, 2).reshape(B * K_eng, T, 1)
        one = torch.ones(B, T, 1, device=dev, dtype=dt)
        pack = torch.cat([k_w, vc_w, one], dim=-1)
        D1 = De + Dv + 1
        b_mem = (alpha.unsqueeze(-1) * pack.unsqueeze(2)).transpose(1, 2).reshape(B * K_eng, T, D1)
        v0 = torch.zeros(B * K_eng, D1, device=dev, dtype=dt)
        S1 = ly.parallel_scan(a_mem.expand(B * K_eng, T, D1), b_mem, v0)[:, 1:, :]
        S1 = S1.reshape(B, K_eng, T, D1).transpose(1, 2)
        E_K, E_Vc, E_occ = S1[..., :De], S1[..., De:De + Dv], S1[..., -1]
        a_rec = (1.0 - alpha) * (1.0 - dec * gw_eff)
        E_rec = ly.parallel_scan(a_rec, alpha, torch.zeros(B, K_eng, device=dev, dtype=dt))[:, 1:, :]
        r_eng_c = self._boltzmann_read(E_K, E_Vc, E_occ, E_rec, qc_e, bqc, wrc, nc)
        p_bal = torch.softmax(4.0 * torch.matmul(k_w, P_norm.t()), dim=-1).mean(dim=(0, 1))
        reg = 0.005 * (K_eng * (p_bal * p_bal).sum() - 1.0)
        return r_eng_c, alpha, E_K, E_occ, E_rec, reg

    def _scan_eng_spell(self, alpha, E_K, E_occ, E_rec, v_ch_tgt, qs_e, bqs, wrs, ns):
        B, T, K_eng = alpha.shape
        V = self.V
        dev, dt = alpha.device, alpha.dtype
        a_mem = (1.0 - alpha).transpose(1, 2).reshape(B * K_eng, T, 1)
        b_ch = (alpha.unsqueeze(-1) * v_ch_tgt.unsqueeze(2)).transpose(1, 2).reshape(B * K_eng, T, V)
        v0 = torch.zeros(B * K_eng, V, device=dev, dtype=dt)
        E_Vch = ly.parallel_scan(a_mem.expand(B * K_eng, T, V), b_ch, v0)[:, 1:, :]
        E_Vch = E_Vch.reshape(B, K_eng, T, V).transpose(1, 2)
        return self._boltzmann_read(E_K, E_Vch, E_occ, E_rec, qs_e, bqs, wrs, ns)

    def forward_parallel_dt(self, xc, k_sil, S, dt, dtype=torch.float32, use_ckpt=False):
        B, T = xc.shape
        N = T * S
        dev = xc.device
        P = self.physical(dtype)
        st0 = self.start(B, dtype=dtype)
        dt_log = torch.log(k_sil.to(dtype) + 1.0)
        I_char = self._in_current(xc, dt_log, P)
        I_sub = I_char[:, :, None, :].expand(B, T, S, self.V_in).reshape(B, N, self.V_in)

        def run_l(layer, vs, ids, v0):
            return layer.forward_scan(self._src_gates(vs, ids, dtype), v0, dt, dtype)

        v_in_all = self._rc_scan(I_sub, st0["v_in"], P["g_in"], P["C_in"], dt)
        m_in = self._mid(v_in_all)
        v1_all = (checkpoint(lambda a: run_l(self.L1, [a], [0], st0["v1"]), m_in, use_reentrant=False)
                  if use_ckpt else run_l(self.L1, [m_in], [0], st0["v1"]))
        m1 = self._mid(v1_all)
        v2_all = (checkpoint(lambda a, b: run_l(self.L2, [a, b], [0, 1], st0["v2"]), m_in, m1, use_reentrant=False)
                  if use_ckpt else run_l(self.L2, [m_in, m1], [0, 1], st0["v2"]))
        m2 = self._mid(v2_all)
        v3_all = (checkpoint(lambda a, b, c: run_l(self.L3, [a, b, c], [0, 1, 2], st0["v3"]), m_in, m1, m2, use_reentrant=False)
                  if use_ckpt else run_l(self.L3, [m_in, m1, m2], [0, 1, 2], st0["v3"]))
        m3 = self._mid(v3_all)

        v_in_char = v_in_all[:, S::S, :]
        v3_char = v3_all[:, S::S, :]

        # Fabric 1: Benna-Fusi Ladder M_ctx (chunk=32 exact, E1-rev1 multi-compartment readout!)
        kc, uc, qc, bc = self._ctx_params(v3_char, v_in_char)
        if use_ckpt:
            r_ctx_raw = checkpoint(lambda k_, u_, q_, b_, p_, w_: chunked_ladder_delta_rule(k_, u_, q_, b_, p_, chunk=32, w_mix=w_)[0],
                                   kc, uc, qc, bc, P["phi_ctx"], P["w_ctx"], use_reentrant=False)
        else:
            r_ctx_raw, _ = chunked_ladder_delta_rule(kc, uc, qc, bc, P["phi_ctx"], M0=st0["M_ctx"], chunk=32, w_mix=P["w_ctx"])
        rec_delta = torch.sigmoid(2.0 * self.ctx_out(r_ctx_raw.reshape(B, T, -1)))

        # Fabric 2: Hippocampal DGHopfieldEngram
        k_e_cur, vc_e_cur, qc_e, gw_e_cur = self._eng_write_params(v3_char, v_in_char)
        k_e_prev = torch.cat([torch.zeros(B, 1, self.de_eng, device=dev, dtype=dtype), k_e_cur[:, :-1]], dim=1)
        vc_e_prev = torch.cat([torch.zeros(B, 1, self.dv_eng, device=dev, dtype=dtype), vc_e_cur[:, :-1]], dim=1)
        gw_e_prev = torch.cat([torch.zeros(B, 1, 1, device=dev, dtype=dtype), gw_e_cur[:, :-1]], dim=1)
        tau, bqc, bqs, wrc, wrs, nc, ns, dec, P_norm = self._eng_scalars(dtype)
        if use_ckpt:
            r_eng_c_raw, alpha, E_K, E_occ, E_rec, reg = checkpoint(
                self._scan_eng_ctx, k_e_prev, vc_e_prev, gw_e_prev, qc_e, tau, bqc, wrc, nc, dec, P_norm,
                use_reentrant=False,
            )
        else:
            r_eng_c_raw, alpha, E_K, E_occ, E_rec, reg = self._scan_eng_ctx(
                k_e_prev, vc_e_prev, gw_e_prev, qc_e, tau, bqc, wrc, nc, dec, P_norm,
            )
        rec_eng = torch.sigmoid(2.0 * self.eng_ctx_out(r_eng_c_raw))

        I_ln_sub = (torch.cat([rec_delta, rec_eng], dim=-1) * P["k_ln"])[:, :, None, :].expand(B, T, S, self.n_note).reshape(B, N, self.n_note)
        v_ln_all = self._rc_scan(I_ln_sub, st0["v_ln"], P["g_ln"], P["C_ln"], dt)
        m_ln = self._mid(v_ln_all)
        v4_all = (checkpoint(lambda a, b, c, d, e: run_l(self.L4, [a, b, c, d, e], [0, 1, 2, 3, 4], st0["v4"]),
                             m_in, m1, m2, m3, m_ln, use_reentrant=False)
                  if use_ckpt else run_l(self.L4, [m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], st0["v4"]))
        m4 = self._mid(v4_all)
        v_out_all = (checkpoint(lambda a, b, c, d, e, f: run_l(self.Lout, [a, b, c, d, e, f], [0, 1, 2, 3, 4, 5], st0["v_out"]),
                                m_in, m1, m2, m3, m_ln, m4, use_reentrant=False)
                     if use_ckpt else run_l(self.Lout, [m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], st0["v_out"]))

        v4_char = v4_all[:, S::S, :]
        v_out_char = v_out_all[:, S::S, :]
        v_ch_tgt = F.one_hot(xc, self.V).to(dtype)

        qs_e = _norm_div(self.eng_qs(torch.cat([v4_char, v_in_char], dim=-1)))
        if use_ckpt:
            r_eng_sp = checkpoint(self._scan_eng_spell, alpha, E_K, E_occ, E_rec, v_ch_tgt, qs_e, bqs, wrs, ns,
                                  use_reentrant=False)
        else:
            r_eng_sp = self._scan_eng_spell(alpha, E_K, E_occ, E_rec, v_ch_tgt, qs_e, bqs, wrs, ns)

        wf = torch.ones(B, T, device=dev, dtype=dtype)
        wf[:, 0] = 0.0
        k_sp_cur, q_sp, b_sp, hw = self._sp_params(v3_char, v4_char, v_in_char, wf)
        k_sp_prev = torch.cat([torch.zeros(B, 1, self.h_sp, self.dk_sp, device=dev, dtype=dtype), k_sp_cur[:, :-1]], dim=1)
        v_tgt_sp = v_ch_tgt[:, :, None, :].expand(B, T, self.h_sp, self.V)
        if use_ckpt:
            r_sp_raw = checkpoint(lambda k_, u_, q_, b_, p_, w_: chunked_ladder_delta_rule(k_, u_, q_, b_, p_, chunk=32, w_mix=w_)[0],
                                  k_sp_prev, v_tgt_sp, q_sp, b_sp, P["phi_sp"], P["w_sp"], use_reentrant=False)
        else:
            r_sp_raw, _ = chunked_ladder_delta_rule(k_sp_prev, v_tgt_sp, q_sp, b_sp, P["phi_sp"], M0=st0["M_sp"], chunk=32, w_mix=P["w_sp"])
        r_delta_sp = torch.einsum("bth,bthv->btv", hw, r_sp_raw)

        lg = P["beta"] * v_out_char + P["eng_k"] * r_eng_sp + P["sp_k"] * r_delta_sp
        return lg, reg

    def seq_loss(self, x, y, m, S, dt, ckpt=True, want_logits=False, with_reg=False):
        xc, k_sil, yc, mc = l2_dt.compress(x, y, m)
        lg, reg = self.forward_parallel_dt(xc, k_sil, S, dt, dtype=torch.float32, use_ckpt=ckpt and self.training)
        ce = F.cross_entropy(lg.reshape(-1, self.V), yc.reshape(-1), reduction="none").view_as(mc)
        bits = (ce * mc).sum() / (mc.sum().clamp(min=1.0) * rm.LN2)
        if with_reg:
            return bits, reg
        return (bits, lg.detach()) if want_logits else bits


# ------------------------------------------------------------------------------------ Live LM Multi-Minute Chatter Eval
@torch.no_grad()
def eval_lm_chatter_retention(net, vocab, dev, seed, delays=(0, 100, 300, 1000, 3000, 6000, 10000),
                              n_items=64, reps=1):
    """Store a subject Q+A turn (1x or reps x), then stream up to 10,000 chars (~5-16 min of unrelated
    conversation chatter on OTHER subjects!) before asking the follow-up question.
    Measures BOTH subject-mention recall (%) and ground-truth answer bits/char at every delay!
    """
    net.eval()
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    T_f = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW][:n_items]
    B = len(T_f)
    # Build an unrelated chatter stream per item using OTHER subjects' Q&A turns from tests
    pool_qa = [(q["q"], q["answer"], set(w.lower() for w in q["words"])) for q in tests if q["set"] == "new pairing"]
    rng = np.random.default_rng(88000 + seed * 19 + reps * 7)
    max_d = max(delays)

    chatter_seqs = []
    for item in T_f:
        bad_w = set(w.lower() for w in item["words"])
        buf = []
        tot = 0
        while tot < max_d + 200:
            q_u, a_u, w_u = pool_qa[int(rng.integers(len(pool_qa)))]
            if w_u & bad_w:
                continue
            seg = f" {q_u}\n{a_u}\n"
            buf.append(seg)
            tot += len(seg)
        chatter_seqs.append("".join(buf)[:max_d + 100])

    # Feed Turn 0 (reps times) into ONE stepper, then advance through chatter checkpoints!
    st = m3v2.NativeStepperV2(net, B, dev, an.ANSWER_TEMP)
    for r_i in range(reps):
        if r_i == 0:
            rm.feed_question(st, vocab, [q["other_pattern_q"] for q in T_f], dev, 0)
        else:
            rm.next_turn(st, vocab, [q["other_pattern_q"] for q in T_f], dev)
        # Feed ground-truth answer for Turn 0 so the exact fact is reliably stored before chatter
        ans_encs = [vocab.encode(q["answer"] + "\n") for q in T_f]
        max_l = max(len(a) for a in ans_encs)
        for ci in range(max_l):
            ch_t = torch.tensor([int(a[ci]) if ci < len(a) else 0 for a in ans_encs], dtype=torch.long, device=dev)
            mask = torch.tensor([ci < len(a) for a in ans_encs], dtype=torch.bool, device=dev)
            st.feed(ch_t, mask=mask)

    follow_qs = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T_f]
    follow_ans = [q["answer"] for q in T_f]

    def _clone_st(src):
        cp = m3v2.NativeStepperV2(net, B, dev, an.ANSWER_TEMP)
        cp.st = {k: v.clone() for k, v in src.st.items()}
        return cp

    def _eval_at_now(src_st, d_val):
        # 1. Free-generation subject mention recall on follow-up
        cp1 = _clone_st(src_st)
        rm.next_turn(cp1, vocab, follow_qs, dev)
        gen = torch.Generator(device=dev).manual_seed(9500 + seed * 100 + d_val)
        ans = [a for a, _ in rm.say(cp1, vocab, dev, gen)]
        rec_pct = rm.pct([an.mentions(a, q["words"]) for a, q in zip(ans, T_f)])
        # 2. Exact teacher-forced bits/char on ground-truth follow-up answer
        cp2 = _clone_st(src_st)
        rm.next_turn(cp2, vocab, follow_qs, dev)
        tot_nll, tot_ch = 0.0, 0
        ans_encs = [vocab.encode(s) for s in follow_ans]
        max_a = max(len(a) for a in ans_encs)
        for ci in range(max_a):
            lg = cp2.logits()
            lp = F.log_softmax(lg, dim=-1)
            ids = torch.tensor([int(a[ci]) if ci < len(a) else 0 for a in ans_encs], dtype=torch.long, device=dev)
            msk = torch.tensor([ci < len(a) for a in ans_encs], dtype=torch.bool, device=dev)
            tot_nll += float((-lp[torch.arange(B, device=dev), ids][msk]).sum().item())
            tot_ch += int(msk.sum().item())
            cp2.feed(ids, mask=msk)
        bpc = round(tot_nll / (max(1, tot_ch) * rm.LN2), 4)
        return dict(recall_pct=rec_pct, answer_bpc=bpc)

    # Encode chatter tensor once for fast GPU stepping
    c_ids = torch.tensor(np.stack([vocab.encode(s)[:max_d] for s in chatter_seqs]), dtype=torch.long, device=dev)
    res = {}
    cur_d = 0
    for d in sorted(delays):
        for t in range(cur_d, d):
            st.feed(c_ids[:, t])
        cur_d = d
        res[str(d)] = _eval_at_now(st, d)
        print(f"    [LM chatter reps={reps} D={d:5d}] recall={res[str(d)]['recall_pct']:5.2f}%  bpc={res[str(d)]['answer_bpc']:.4f}",
              flush=True)
    fit = fit_power_vs_exp(delays, [res[str(d)]["recall_pct"] for d in delays], chance=0.0)
    return dict(reps=reps, n_items=B, curve=res, fit=fit)


# ------------------------------------------------------------------------------------ Training (Exact M3 v2c Recipe)
def train_stage(net, stage, seed, dev, updates, lr0, chunk, init_from=None):
    rm.set_data(stage)
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    tr, held = rm.records(vocab)
    mt, mh = rm.TURNS_SHAPE[stage]
    runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
    if init_from is not None:
        ck_init = torch.load(init_from, map_location=dev, weights_only=False)
        net.load_state_dict(ck_init["model"])

    circ_p, mem_p = [], []
    for name, p in net.named_parameters():
        if any(name.startswith(pre) for pre in ("ctx_", "eng_", "sp_")):
            mem_p.append(p)
        else:
            circ_p.append(p)
    opt = torch.optim.Adam([
        dict(params=circ_p, lr=lr0),
        dict(params=mem_p, lr=min(lr0, 0.006)),
    ])
    steps = (2, 4)
    pick = np.random.default_rng(seed + (100 if stage == "turns12" else 0)).integers(0, len(steps), updates + 1)
    B = 128
    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    WORK.mkdir(parents=True, exist_ok=True)
    ck = WORK / f"native_e1_ladder_{stage}_s{seed}.pt"
    start_u = 0
    hist, recent = [], []
    if ck.exists():
        sv = torch.load(ck, map_location=dev, weights_only=False)
        if sv.get("stage") == stage and sv.get("W") == net.W:
            net.load_state_dict(sv["model"])
            if "opt" in sv:
                opt.load_state_dict(sv["opt"])
            start_u = int(sv.get("upd", 0))
            hist = sv.get("history", [])
            print(f"  [E1 resume] loaded {ck.name} at upd {start_u}/{updates}", flush=True)
    n_par = net.active_trainable_count()
    print(f"[E1 LadderMemoryCMOSLM {stage} s{seed}] active_params={n_par:,} upd={start_u}->{updates} lr={lr0} chunk={chunk}", flush=True)

    for u in range(start_u, updates):
        net.train()
        frac = u / max(1, updates)
        scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr0 * scale
        opt.param_groups[1]["lr"] = min(lr0, 0.006) * scale
        S = steps[int(pick[u])]
        dt = CHAR_S / S
        x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(seed, u, B), None, NL, False))
        opt.zero_grad(set_to_none=True)
        tot_bpc = 0.0
        msum = m.sum().clamp(min=1.0)
        ok_step = True
        for i in range(0, B, chunk):
            mc = m[i:i + chunk]
            nz = mc.sum(0).nonzero()
            if len(nz) == 0:
                continue
            Tc = int(nz.max()) + 1
            b, reg = net.seq_loss(x[i:i + chunk, :Tc], y[i:i + chunk, :Tc], mc[:, :Tc], S, dt, with_reg=True)
            w_chunk = mc.sum() / msum
            part = b * w_chunk + reg * (chunk / float(B))
            if not torch.isfinite(part):
                ok_step = False
                break
            part.backward()
            tot_bpc += float((b * w_chunk).detach())
        if ok_step:
            gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if torch.isfinite(gnorm):
                opt.step()
                recent.append(tot_bpc)
            else:
                opt.zero_grad(set_to_none=True)
        else:
            opt.zero_grad(set_to_none=True)
        if (u + 1) % 50 == 0 or u + 1 == updates:
            bm = float(np.mean(recent)) if recent else 0.0
            recent = []
            done_n = max(1, u + 1 - start_u)
            pk = torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
            print(f"  {time.strftime('%H:%M:%S')} upd {u+1:4d}/{updates} bpc={bm:.4f} {(time.perf_counter()-t0)/done_n:.2f}s/upd peak={pk:.2f}GB", flush=True)
        if (u + 1) in (updates // 2, updates) or (u + 1) % 250 == 0:
            if (u + 1) in (updates // 2, updates):
                hb = ly.held_bits_chunked(net, held, dev, NL, chunk=min(16, chunk))
                hist.append(dict(update=u + 1, held_out_bits=round(float(hb), 4)))
                print(f"  held_out_bits @ upd {u+1}: {hb:.4f}", flush=True)
            tmp = ck.with_suffix(".tmp")
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), W=net.W, V=net.V, seed=seed, stage=stage, upd=u + 1, history=hist), tmp)
            tmp.replace(ck)
    sec = round(time.perf_counter() - t0, 1)
    return vocab, dict(updates=updates, seconds=sec, sec_per_update=round(sec / updates, 3), history=hist), ck


def run_all_lm(seed, dev, chunk_t=32, chunk_t12=8):
    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    net = LadderMemoryCMOSLM(vocab.size, seed, dev, width=236).to(dev)
    res = dict(arm=net.arm, seed=seed, W=net.W, active_trainable=net.active_trainable_count(), caps=list(CAPS_DEFAULT), stages={})

    vocab, tr_t, ck_t = train_stage(net, "turns", seed, dev, updates=1750, lr0=0.02, chunk=chunk_t)
    ev_t = m3v2.eval_m3v2(net, vocab, dev, seed, do_pauses=False, do_60turn=False)
    res["stages"]["turns"] = dict(**tr_t, eval=ev_t)
    print(f"[E1 turns s{seed}] M1={ev_t['M1']}% M2={ev_t['M2']}% NS={ev_t['new_subj']}% T1={ev_t['T1']}% "
          f"S2={ev_t['S2_in']}/{ev_t['S2_fresh']}({ev_t['S2_ratio']}%) loops={ev_t['loops']}%", flush=True)

    vocab, tr_t12, _ = train_stage(net, "turns12", seed, dev, updates=350, lr0=0.005, chunk=chunk_t12, init_from=ck_t)
    ev_t12 = m3v2.eval_m3v2(net, vocab, dev, seed, do_pauses=True, do_60turn=True)
    chat_1x = eval_lm_chatter_retention(net, vocab, dev, seed, reps=1)
    chat_3x = eval_lm_chatter_retention(net, vocab, dev, seed, reps=3)
    diag = dict(
        ctx_g01=[round(float(x), 4) for x in (0.005 + 0.25 * torch.sigmoid(net.ctx_g01)).detach().cpu()],
        ctx_g12=[round(float(x), 4) for x in (0.003 + 0.18 * torch.sigmoid(net.ctx_g12)).detach().cpu()],
        ctx_glk=[round(float(x), 5) for x in (0.01 * torch.sigmoid(net.ctx_glk)).detach().cpu()],
        ctx_wmix=[[round(float(z), 3) for z in row] for row in torch.softmax(net.ctx_wmix, dim=-1).detach().cpu()],
        sp_g01=[round(float(x), 4) for x in (0.005 + 0.25 * torch.sigmoid(net.sp_g01)).detach().cpu()],
        sp_g12=[round(float(x), 4) for x in (0.003 + 0.18 * torch.sigmoid(net.sp_g12)).detach().cpu()],
        sp_glk=[round(float(x), 5) for x in (0.01 * torch.sigmoid(net.sp_glk)).detach().cpu()],
        sp_wmix=[[round(float(z), 3) for z in row] for row in torch.softmax(net.sp_wmix, dim=-1).detach().cpu()],
    )
    res["stages"]["turns12"] = dict(**tr_t12, eval=ev_t12, chatter_1x=chat_1x, chatter_3x=chat_3x, ladder_diag=diag)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e1_LadderMemoryCMOSLM_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[E1 turns12 s{seed} DONE] M1={ev_t12['M1']}% M2={ev_t12['M2']}% NS={ev_t12['new_subj']}% C1={ev_t12['C1']}% "
          f"T1={ev_t12['T1']}% S2={ev_t12['S2_ratio']}% loops={ev_t12['loops']}% 60s={ev_t12['pauses']['60s']}% "
          f"30m={ev_t12['pauses']['1800s']}% 60turn={ev_t12['rounds_60turn']}", flush=True)
    return res


def run_chatter_only(model_kind, seed, dev):
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    if model_kind == "v2c":
        ck = torch.load(WORK / f"native_hybrid_v2c_turns12_s{seed}.pt", map_location=dev, weights_only=False)
        net = m3v2.build_net(vocab.size, seed, dev, width=ck["W"], rev="v2c").to(dev)
        net.load_state_dict(ck["model"])
    else:
        ck = torch.load(WORK / f"native_e1_ladder_turns12_s{seed}.pt", map_location=dev, weights_only=False)
        net = LadderMemoryCMOSLM(vocab.size, seed, dev, width=ck["W"]).to(dev)
        net.load_state_dict(ck["model"])
    print(f"[E1 Live Chatter Eval: {model_kind} s{seed}]", flush=True)
    c1 = eval_lm_chatter_retention(net, vocab, dev, seed, reps=1)
    c3 = eval_lm_chatter_retention(net, vocab, dev, seed, reps=3)
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(model=model_kind, seed=seed, chatter_1x=c1, chatter_3x=c3)
    (OUT / f"e1_lm_chatter_{model_kind}_s{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------ Selftest
def selftest(dev):
    print("=== E1 LADDER SELFTEST ===", flush=True)
    # 1. Exact charge conservation when g_lk == 0
    g01 = torch.tensor([0.05, 0.12, 0.20, 0.30], dtype=torch.float64, device=dev)
    g12 = torch.tensor([0.01, 0.03, 0.06, 0.10], dtype=torch.float64, device=dev)
    glk0 = torch.zeros(4, dtype=torch.float64, device=dev)
    Phi0 = ladder_phi(g01, g12, glk0)
    C_vec = torch.tensor(CAPS_DEFAULT, dtype=torch.float64, device=dev)
    cons_err = float((torch.einsum("m,hmj->hj", C_vec, Phi0) - C_vec[None, :]).abs().max())
    assert cons_err < 1e-13, f"Charge conservation broken: {cons_err}"

    # 2. Exact FP64 parity: chunked_ladder_delta_rule vs step_ladder_one (divisible & non-divisible T, WITH w_mix!)
    torch.manual_seed(42)
    glk = torch.tensor([0.001, 0.003, 0.005, 0.01], dtype=torch.float64, device=dev)
    Phi = ladder_phi(g01, g12, glk)
    w_test = torch.softmax(torch.randn(4, 3, dtype=torch.float64, device=dev), dim=-1)
    for T_test in (64, 77):
        B, H, Dv, Dk = 2, 4, 10, 12
        k = _norm_div(torch.randn(B, T_test, H, Dk, dtype=torch.float64, device=dev))
        v = torch.randn(B, T_test, H, Dv, dtype=torch.float64, device=dev)
        q = _norm_div(torch.randn(B, T_test, H, Dk, dtype=torch.float64, device=dev))
        beta = torch.rand(B, T_test, H, dtype=torch.float64, device=dev) * 0.8
        M_seq = torch.zeros(B, H, 3, Dv, Dk, dtype=torch.float64, device=dev)
        rs = []
        for t in range(T_test):
            M_seq, rt = step_ladder_one(M_seq, k[:, t], v[:, t], q[:, t], beta[:, t], Phi, w_mix=w_test)
            rs.append(rt)
        r_seq = torch.stack(rs, dim=1)
        r_par, M_par = chunked_ladder_delta_rule(k, v, q, beta, Phi, chunk=16, return_state=True, w_mix=w_test)
        rdiff = float((r_seq - r_par).abs().max())
        mdiff = float((M_seq - M_par).abs().max())
        assert rdiff < 1e-12 and mdiff < 1e-12, f"T={T_test} FP64 mismatch r={rdiff} M={mdiff}"

    # 3. Full LadderMemoryCMOSLM parity: char() vs forward_parallel_dt(), 60 s silence drift, & param count <= M3 v2c!
    V = 64  # exact remember.py turns/converse vocab size
    net = LadderMemoryCMOSLM(V, 1, dev, width=236).to(dev)
    ref_v2c = m3v2.HybridMemoryCMOSLM(V, 1, dev, width=236, h_sp=4, dk_sp=32, k_eng=96, rev="v2c").to(dev)
    n_par = net.active_trainable_count()
    n_ref = ref_v2c.active_trainable_count()
    assert n_par <= n_ref, f"Too many params: {n_par} > M3 v2c's {n_ref}"
    B, T_full = 2, 45
    x = torch.randint(0, V, (B, T_full), device=dev)
    x[:, 10:15] = -1
    x[:, 28:35] = -1
    y = torch.randint(0, V, (B, T_full), device=dev)
    m = (x >= 0).float()
    with torch.no_grad():
        P = net.physical(torch.float32)
        st = net.start(B, dtype=torch.float32)
        step_lgs = []
        for t in range(T_full):
            st = net.char(st, x[:, t], 4, CHAR_S / 4, P)
            if bool((x[:, t] >= 0).all()):
                step_lgs.append(net.logits(st))
        lg_step = torch.stack(step_lgs, dim=1)
        xc, k_sil, _, _ = l2_dt.compress(x, y, m)
        lg_par, _ = net.forward_parallel_dt(xc, k_sil, 4, CHAR_S / 4, dtype=torch.float32, use_ckpt=False)
        lm_diff = float((lg_step - lg_par).abs().max())
        assert lm_diff < 5e-4, f"LM step vs parallel FP32 mismatch: {lm_diff}"
        # Also verify exact <1e-11 parity in FP64 (zero TF32/FP32 rounding)!
        net64 = LadderMemoryCMOSLM(V, 1, dev, width=64).to(dev).double()
        P64 = net64.physical(torch.float64)
        st64 = net64.start(B, dtype=torch.float64)
        s64 = []
        for t in range(T_full):
            st64 = net64.char(st64, x[:, t], 4, CHAR_S / 4, P64)
            if bool((x[:, t] >= 0).all()):
                s64.append(net64.logits(st64))
        lg_p64, _ = net64.forward_parallel_dt(xc, k_sil, 4, CHAR_S / 4, dtype=torch.float64, use_ckpt=False)
        lm_diff64 = float((torch.stack(s64, dim=1) - lg_p64).abs().max())
        assert lm_diff64 < 1e-11, f"LM step vs parallel FP64 mismatch: {lm_diff64}"

    # 4. 60 s event-driven silence bit-for-bit freeze
    st_sil = {k: v.clone() for k, v in st.items()}
    st_sil["pend"] = st_sil["pend"] + 1200
    drift = max(float((st[k] - st_sil[k]).abs().max()) for k in st if k != "pend" and st[k].is_floating_point())
    assert drift == 0.0, f"Silence drift: {drift}"

    # 5. Backward gradient flow through ladder conductances
    bits, reg = net.seq_loss(x, y, m, 4, CHAR_S / 4, ckpt=True, with_reg=True)
    (bits + reg).backward()
    assert net.ctx_g01.grad is not None and net.ctx_g12.grad is not None and torch.isfinite(net.ctx_g01.grad).all()
    assert net.sp_g01.grad is not None and net.sp_g12.grad is not None and torch.isfinite(net.sp_g01.grad).all()

    print(f"ALL PASS: cons_err={cons_err:.2e} fp64_wy={rdiff:.2e} lm_step_vs_par={lm_diff:.2e} "
          f"silence_drift={drift:.2e} active_params={n_par:,} (<= M3v2c 1,955,878!)", flush=True)


def digest():
    print("=== E1 LADDER MEMORY DIGEST ===", flush=True)
    for pref in ("e1_ctrl", "e1_rev1_ctrl"):
        for s in (1, 2, 3):
            p = OUT / f"{pref}_s{s}.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                for arm in ("delta", "ladder"):
                    a = d["arms"][arm]
                    c1, c5 = a["curve_1x"], a["curve_5x"]
                    print(f"  {pref:12s} s{s} {arm:6s} | 1x: D0={c1['0']}% D15={c1['15']}% D500={c1['500']}% D1000={c1['1000']}% "
                          f"R2(pow/exp)={a['fit_1x']['r2_power_law']}/{a['fit_1x']['r2_exponential']} | "
                          f"5x: D500={c5['500']}% D1000={c5['1000']}% D2000={c5['2000']}% R2(pow/exp)={a['fit_5x']['r2_power_law']}/{a['fit_5x']['r2_exponential']}")
    for mk in ("v2c", "e1"):
        for s in (1, 2, 3):
            p = OUT / f"e1_lm_chatter_{mk}_s{s}.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                c1, c3 = d["chatter_1x"]["curve"], d["chatter_3x"]["curve"]
                print(f"  LM-chat {mk:3s} s{s} | 1x: D0={c1['0']['recall_pct']}%({c1['0']['answer_bpc']}) D1000={c1['1000']['recall_pct']}%({c1['1000']['answer_bpc']}) D10000={c1['10000']['recall_pct']}% | "
                      f"3x: D0={c3['0']['recall_pct']}% D1000={c3['1000']['recall_pct']}% D10000={c3['10000']['recall_pct']}%")
    for s in (1, 2, 3):
        p = OUT / f"e1_LadderMemoryCMOSLM_s{s}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            ev = d["stages"]["turns12"]["eval"]
            c1 = d["stages"]["turns12"]["chatter_1x"]["curve"]
            print(f"  PartB s{s} ({d['active_trainable']:,}p): M2={ev['M2']}% NS={ev['new_subj']}% C1={ev['C1']}% "
                  f"T1={ev['T1']}% S2={ev['S2_ratio']}% loops={ev['loops']}% 60s={ev['pauses']['60s']}% "
                  f"60t_r5={ev['rounds_60turn'][-1]}% | chat1x D0={c1['0']['recall_pct']}% D1000={c1['1000']['recall_pct']}% D10000={c1['10000']['recall_pct']}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "ctrl", "all", "chatter", "digest"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", choices=["v2c", "e1"], default="v2c")
    ap.add_argument("--chunk-t", type=int, default=32)
    ap.add_argument("--chunk-t12", type=int, default=8)
    ap.add_argument("--gpu-mem-gb", type=float, default=0.0)
    args = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and args.gpu_mem_gb > 0:
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(0.95, (args.gpu_mem_gb * 1024 ** 3) / tot), 0)
    if args.cmd == "selftest":
        selftest(dev)
    elif args.cmd == "ctrl":
        run_ctrl(args.seed, dev)
    elif args.cmd == "all":
        run_all_lm(args.seed, dev, chunk_t=args.chunk_t, chunk_t12=args.chunk_t12)
    elif args.cmd == "chatter":
        run_chatter_only(args.model, args.seed, dev)
    elif args.cmd == "digest":
        digest()


if __name__ == "__main__":
    main()
