"""Gauntlet M3 v2: Complementary Dual-Fabric Circuit-Native Memory (Cortical DeltaCMOS Crossbars +
Hippocampal DGHopfieldEngram Episodic Bank + Event-Driven dt Silence) — ZERO External Token Ring!
(13 December 2026; pre-registered in pass_marks_native_memory.txt).

Imports layered.py, remember.py, answer.py, turns.py, talk.py, l2_dt.py UNCHANGED (zero edits to layered.py!).
Replaces the external 256-token FIFO ring buffer completely with TWO complementary physical circuit-native memory systems:
  1. Cortical DeltaCMOS Crossbars (parallel-doubling WY gated Delta-rule):
       - M_ctx   (4 x 32 x 32): continuous working context -> 16 of Layer 4's 32 recall lanes.
       - M_spell (2 x 73 x 32): lightweight distributed local bigram/trigram fallback -> output logits.
  2. Hippocampal DGHopfieldEngram Episodic Bank (K_eng = 96 neural engram cells, ZERO FIFO tape!):
       - Dentate Gyrus sparse lateral-inhibition routing (P_dg: 96 orthogonal spherical receptive fields + homeostasis).
       - Salience-gated one-shot RC relaxation writes (alpha = g_w * p_dg / max(p_dg) in [0, 1]; exact bounded [0, 1]
         memristors for V_ch & occ, automatic in-place overwrite on collision -> zero 60-turn duplicate crowding!).
       - Native recency capacitor rec[m] + sharp Modern-Hopfield Boltzmann readouts:
           * r_eng_ctx -> other 16 recall lanes of Layer 4 (closes M3 v1's T1 follow-up gap!)
           * r_eng_sp  -> output logits (zero linear superposition blur -> closes M3 v1's new_subj OOV spelling gap!)
       - Computed in O(log T) via layered.parallel_scan -> 100% exact match to character-by-character stepping!
  3. Event-Driven Silence & Elapsed-Time Input (l2_dt.py physics):
       - Silent ticks take ZERO steps -> voltages, crossbars, and all 96 engrams freeze bit-for-bit over 60 s or 30 min!
       - Next heard character receives elapsed-time input k_dt * log(k_sil + 1) / log(51).

Usage (from lane_bench/):
  python -I -B -u native_mem_lm_v2.py selftest
  python -I -B -u native_mem_lm_v2.py all --seed 1 --chunk-t 32 --chunk-t12 8 --gpu-mem-gb 4.5
  python -I -B -u native_mem_lm_v2.py eval --seed 1 --gpu-mem-gb 2.5
  python -I -B -u native_mem_lm_v2.py digest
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
import native_mem_lm as m3v1  # noqa: E402  (reuses exact chunked_delta_rule & step_delta_one!)
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "native_memory" / "m3_v2"
WORK = rm.WORK
CHAR_S = talk.CHAR_S
DT_SCALE = 1.0 / math.log(rm.SIL_MAX + 1.0)


def _norm_div(x, eps=1e-5):
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _init_spherical_dg(k_eng: int, d_e: int, seed: int, dev) -> torch.Tensor:
    """Stacked QR-orthogonal receptive fields uniformly tiling the unit hypersphere S^{d_e - 1}."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    blocks = []
    n_blk = (k_eng + d_e - 1) // d_e
    for _ in range(n_blk):
        q, _ = torch.linalg.qr(torch.randn(d_e, d_e, generator=g))
        blocks.append(q)
    return torch.cat(blocks, dim=0)[:k_eng].to(device=dev, dtype=torch.float32)


# ------------------------------------------------------------------------------------ HybridMemoryCMOSLM
class HybridMemoryCMOSLM(nn.Module):
    """4-layer 2-gate CMOS backbone + Cortical DeltaCMOS Crossbars (M_ctx, M_spell) +
    Hippocampal DGHopfieldEngram Episodic Bank (K_eng=96) + Event-Driven dt Silence. ZERO token ring!"""

    def __init__(self, V, seed, dev, width=236, h_ctx=4, dk_ctx=32, dv_ctx=32,
                 h_sp=2, dk_sp=32, k_eng=96, de_eng=32, dv_eng=16, rev="v2a"):
        super().__init__()
        self.arm, self.V, self.V_in, self.W, self.rev = "HybridMemoryCMOSLM", V, V + 1, width, rev
        self.gpn = 2
        self.h_ctx, self.dk_ctx, self.dv_ctx = h_ctx, dk_ctx, dv_ctx
        self.h_sp, self.dk_sp = h_sp, dk_sp
        self.k_eng, self.de_eng, self.dv_eng = k_eng, de_eng, dv_eng
        self.n_note = 32  # 16 cortical M_ctx lanes + 16 hippocampal DGHopfieldEngram lanes!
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

        # Fabric 1: Cortical DeltaCMOS Context Crossbar M_ctx -> 16 recall lanes
        self.ctx_k = nn.Linear(W, h_ctx * dk_ctx, device=dev)
        self.ctx_u = nn.Linear(W, h_ctx * dv_ctx, device=dev)
        self.ctx_q = nn.Linear(W + Vi, h_ctx * dk_ctx, device=dev)
        self.ctx_beta = nn.Linear(W, h_ctx, device=dev)
        self.ctx_gamma = nn.Linear(W, h_ctx, device=dev)
        self.ctx_out = nn.Linear(h_ctx * dv_ctx, 16, device=dev)
        with torch.no_grad():
            self.ctx_beta.bias.fill_(-0.6)
            self.ctx_gamma.bias.fill_(3.0)

        # Fabric 2: Hippocampal DGHopfieldEngram Episodic Bank (K_eng = 96 slots!) -> 16 recall lanes + crisp OOV spelling!
        self.eng_k = nn.Linear(W + Vi, de_eng, device=dev)
        self.eng_vc = nn.Linear(W, dv_eng, device=dev)
        self.eng_qc = nn.Linear(W + Vi, de_eng, device=dev)
        self.eng_qs = nn.Linear(W + Vi, de_eng, device=dev)
        self.eng_gw = nn.Linear(W + Vi, 1, device=dev)
        self.eng_P = nn.Parameter(_init_spherical_dg(k_eng, de_eng, seed * 71 + 7, dev))
        tau_init = 18.0 if rev == "v2b" else (8.0 if rev == "v2c" else 16.0)
        self.eng_log_tau = nn.Parameter(torch.tensor(math.log(tau_init), device=dev))
        self.eng_log_bqc = nn.Parameter(torch.tensor(math.log(8.0), device=dev))
        self.eng_log_bqs = nn.Parameter(torch.tensor(math.log(10.0), device=dev))
        self.eng_wrc = nn.Parameter(torch.tensor(1.0 if rev in ("v2b", "v2c") else 1.5, device=dev))
        self.eng_wrs = nn.Parameter(torch.tensor(1.5 if rev in ("v2b", "v2c") else 2.0, device=dev))
        self.eng_null_c = nn.Parameter(torch.tensor(1.5, device=dev))
        self.eng_null_s = nn.Parameter(torch.tensor(2.0, device=dev))
        self.eng_raw_dec = nn.Parameter(torch.tensor(-1.5, device=dev))  # dec ~ 0.011/write (half-life ~60 salient writes!)
        self.eng_ctx_out = nn.Linear(dv_eng, 16, device=dev)
        with torch.no_grad():
            self.eng_gw.bias.fill_(1.0 if rev == "v2b" else 0.5)  # open at init for immediate OOV & follow-up binding!

        # Fabric 3: Lightweight Cortical DeltaCMOS Spelling Fallback (H=2, Dk=32)
        self.sp_k = nn.Linear(W + Vi, h_sp * dk_sp, device=dev)
        self.sp_q = nn.Linear(W + Vi, h_sp * dk_sp, device=dev)
        self.sp_beta = nn.Linear(W, h_sp, device=dev)
        self.sp_gamma = nn.Linear(W, h_sp, device=dev)
        self.sp_head_w = nn.Linear(W, h_sp, device=dev)
        with torch.no_grad():
            self.sp_beta.bias.fill_(0.2)
            self.sp_gamma.bias.fill_(3.2)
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

    def physical(self, dtype=torch.float32):
        g_in, C_in = self._cap_rc(self.c_in, self.w_leak_in, dtype)
        g_ln, C_ln = self._cap_rc(self.c_lane, self.w_leak_lane, dtype)
        return dict(
            g_in=g_in, C_in=C_in, g_ln=g_ln, C_ln=C_ln,
            k_in=(K_MAX * torch.sigmoid(self.in_gain)).to(dtype),
            k_dt=(K_MAX * torch.sigmoid(self.dt_gain)).to(dtype),
            k_ln=(K_MAX * torch.sigmoid(self.lane_gain)).to(dtype),
            L1=self.L1.physical(dtype), L2=self.L2.physical(dtype),
            L3=self.L3.physical(dtype), L4=self.L4.physical(dtype),
            Lout=self.Lout.physical(dtype),
            beta=self.beta.to(dtype),
            eng_k=self.log_eng_k.exp().to(dtype),
            sp_k=self.log_sp_k.exp().to(dtype),
            dtype=dtype,
        )

    def _eng_scalars(self, dtype):
        tau_lo = 14.0 if self.rev == "v2b" else (3.0 if self.rev == "v2c" else 6.0)
        tau_hi = 20.0 if self.rev == "v2c" else 32.0
        tau = self.eng_log_tau.exp().clamp(tau_lo, tau_hi).to(dtype)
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
            # Fabric 1: Cortical DeltaCMOS M_ctx
            M_ctx=torch.zeros(B, self.h_ctx, self.dv_ctx, self.dk_ctx, device=dev, dtype=dtype),
            # Fabric 2: Hippocampal DGHopfieldEngram (K_eng = 96 slots, ZERO token ring!)
            E_K=torch.zeros(B, self.k_eng, self.de_eng, device=dev, dtype=dtype),
            E_Vc=torch.zeros(B, self.k_eng, self.dv_eng, device=dev, dtype=dtype),
            E_Vch=torch.zeros(B, self.k_eng, V, device=dev, dtype=dtype),
            E_occ=torch.zeros(B, self.k_eng, device=dev, dtype=dtype),
            E_rec=torch.zeros(B, self.k_eng, device=dev, dtype=dtype),
            prev_k_eng=torch.zeros(B, self.de_eng, device=dev, dtype=dtype),
            prev_vc_eng=torch.zeros(B, self.dv_eng, device=dev, dtype=dtype),
            prev_gw_eng=torch.zeros(B, 1, device=dev, dtype=dtype),
            # Fabric 3: Lightweight Cortical DeltaCMOS M_spell
            M_sp=torch.zeros(B, self.h_sp, V, self.dk_sp, device=dev, dtype=dtype),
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
        gamma = 0.92 + 0.08 * torch.sigmoid(self.ctx_gamma(v3))
        return k, u, q, beta, gamma

    def _eng_write_params(self, v3, v_in):
        x = torch.cat([v3, v_in], dim=-1)
        k = _norm_div(self.eng_k(x))
        vc = torch.tanh(self.eng_vc(v3))
        qc = _norm_div(self.eng_qc(x))
        gw = torch.sigmoid(self.eng_gw(x))
        return k, vc, qc, gw

    def _sp_params(self, v3, v4, v_in, wf):
        sh = v3.shape[:-1]
        k = _norm_div(self.sp_k(torch.cat([v3, v_in], dim=-1)).view(*sh, self.h_sp, self.dk_sp))
        q = _norm_div(self.sp_q(torch.cat([v4, v_in], dim=-1)).view(*sh, self.h_sp, self.dk_sp))
        w = wf[..., None]
        beta = torch.sigmoid(self.sp_beta(v3)) * w
        gamma = (0.92 + 0.08 * torch.sigmoid(self.sp_gamma(v3))) * w + (1.0 - w)
        hw = torch.softmax(self.sp_head_w(v4), dim=-1)
        return k, q, beta, gamma, hw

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

    # ---- Exact character-by-character stepping (event-driven silence!)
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

        # 1. Layers 1..3 over S substeps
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

        # 2. Fabric 1: Cortical DeltaCMOS M_ctx
        kc, uc, qc, bc, gc = self._ctx_params(v3, v_in)
        M_ctx_new, r_ctx_raw = m3v1.step_delta_one(st["M_ctx"], kc, uc, qc, bc, gc)
        rec_delta = torch.sigmoid(2.0 * self.ctx_out(r_ctx_raw.reshape(B, -1)))  # (B, 16)

        # 3. Fabric 2: Hippocampal DGHopfieldEngram update (causal STDP: prev_k -> arriving ch!) & context recall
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
        if self.rev in ("v2b", "v2c"):
            # Physical bounded [0, 1] RC recency capacitor: pure recency, ZERO boilerplate frequency pile-up!
            E_rec_new = (1.0 - alpha) * (1.0 - dec * gw_eff) * st["E_rec"] + alpha
        else:
            E_rec_new = (1.0 - dec * gw_eff) * st["E_rec"] + alpha
        r_eng_c_raw = self._boltzmann_read(E_K_new, E_Vc_new, E_occ_new, E_rec_new, qc_e, bqc, wrc, nc)
        rec_eng = torch.sigmoid(2.0 * self.eng_ctx_out(r_eng_c_raw))              # (B, 16)

        rec = torch.cat([rec_delta, rec_eng], dim=-1)                             # (B, 32)
        I_ln = rec * P["k_ln"]

        # 4. Layer 4 & Output over S substeps
        v_ln, v4, v_out = st["v_ln"], st["v4"], st["v_out"]
        for s in range(S):
            m_in, m1, m2, m3 = in_m[s], l1_m[s], l2_m[s], l3_m[s]
            v_ln_n = self._rc_step_one(I_ln, v_ln, P["g_ln"], P["C_ln"], dt)
            m_ln = 0.5 * (v_ln + v_ln_n)
            v4_n = self.L4.step_one(self._src_gates([m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], dtype), v4, dt, P["L4"])
            m4 = 0.5 * (v4 + v4_n)
            v_out = self.Lout.step_one(self._src_gates([m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], dtype), v_out, dt, P["Lout"])
            v_ln, v4 = v_ln_n, v4_n

        # 5. Layer-4 Hippocampal Spelling Readout + Lightweight Cortical DeltaCMOS M_spell
        qs_e = _norm_div(self.eng_qs(torch.cat([v4, v_in], dim=-1)))
        r_eng_sp = self._boltzmann_read(E_K_new, E_Vch_new, E_occ_new, E_rec_new, qs_e, bqs, wrs, ns)

        k_sp_cur, q_sp, b_sp, g_sp, hw = self._sp_params(v3, v4, v_in, hp_f)
        v_tgt_sp = v_ch_tgt[:, None, :].expand(B, self.h_sp, self.V)
        M_sp_new, r_sp_raw = m3v1.step_delta_one(st["M_sp"], st["prev_k_sp"], v_tgt_sp, q_sp, b_sp, g_sp)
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

    # ---- 100% O(log T) Parallel Training Forward (exact match to char()!)
    def _scan_eng_ctx(self, k_w, vc_w, gw_eff, qc_e, tau, bqc, wrc, nc, dec, P_norm):
        B, T, De = k_w.shape
        Dv, K_eng = self.dv_eng, self.k_eng
        dev, dt = k_w.device, k_w.dtype
        alpha, p_dg = self._eng_alpha(k_w, gw_eff, tau, P_norm)            # (B, T, K_eng)
        a_mem = (1.0 - alpha).transpose(1, 2).reshape(B * K_eng, T, 1)
        one = torch.ones(B, T, 1, device=dev, dtype=dt)
        pack = torch.cat([k_w, vc_w, one], dim=-1)                         # (B, T, De+Dv+1)
        D1 = De + Dv + 1
        b_mem = (alpha.unsqueeze(-1) * pack.unsqueeze(2)).transpose(1, 2).reshape(B * K_eng, T, D1)
        v0 = torch.zeros(B * K_eng, D1, device=dev, dtype=dt)
        S1 = ly.parallel_scan(a_mem.expand(B * K_eng, T, D1), b_mem, v0)[:, 1:, :]
        S1 = S1.reshape(B, K_eng, T, D1).transpose(1, 2)                   # (B, T, K_eng, D1)
        E_K, E_Vc, E_occ = S1[..., :De], S1[..., De:De + Dv], S1[..., -1]
        if self.rev in ("v2b", "v2c"):
            # Bounded [0, 1] physical RC recency capacitor via exact O(log T) parallel_scan!
            a_rec = (1.0 - alpha) * (1.0 - dec * gw_eff)
        else:
            a_rec = (1.0 - dec * gw_eff).expand(B, T, K_eng)
        E_rec = ly.parallel_scan(a_rec, alpha, torch.zeros(B, K_eng, device=dev, dtype=dt))[:, 1:, :]
        r_eng_c = self._boltzmann_read(E_K, E_Vc, E_occ, E_rec, qc_e, bqc, wrc, nc)
        if self.rev == "v2c":
            # Gentle decoupled Dentate Gyrus homeostasis (temp=4.0, wt=0.005) + ZERO ATP choke; keeps sparse population code!
            p_bal = torch.softmax(4.0 * torch.matmul(k_w, P_norm.t()), dim=-1).mean(dim=(0, 1))
            reg = 0.005 * (K_eng * (p_bal * p_bal).sum() - 1.0)
        elif self.rev == "v2b":
            p_bal = torch.softmax(4.0 * torch.matmul(k_w, P_norm.t()), dim=-1).mean(dim=(0, 1))
            reg = 0.01 * (K_eng * (p_bal * p_bal).sum() - 1.0)
        else:
            p_bar = p_dg.mean(dim=(0, 1))
            reg = 0.02 * (K_eng * (p_bar * p_bar).sum() - 1.0) + 0.005 * gw_eff.mean()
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

        # Layers 1..3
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

        # Fabric 1: Cortical DeltaCMOS M_ctx -> 16 lanes
        kc, uc, qc, bc, gc = self._ctx_params(v3_char, v_in_char)
        if use_ckpt:
            r_ctx_raw = checkpoint(lambda k_, u_, q_, b_, g_: m3v1.chunked_delta_rule(k_, u_, q_, b_, g_, chunk=16)[0],
                                   kc, uc, qc, bc, gc, use_reentrant=False)
        else:
            r_ctx_raw, _ = m3v1.chunked_delta_rule(kc, uc, qc, bc, gc, M0=st0["M_ctx"], chunk=16)
        rec_delta = torch.sigmoid(2.0 * self.ctx_out(r_ctx_raw.reshape(B, T, -1)))

        # Fabric 2 (Context): Hippocampal DGHopfieldEngram -> 16 lanes
        k_e_cur, vc_e_cur, qc_e, gw_e_cur = self._eng_write_params(v3_char, v_in_char)
        z_k = torch.zeros(B, 1, self.de_eng, device=dev, dtype=dtype)
        z_v = torch.zeros(B, 1, self.dv_eng, device=dev, dtype=dtype)
        z_g = torch.zeros(B, 1, 1, device=dev, dtype=dtype)
        k_e_prev = torch.cat([z_k, k_e_cur[:, :-1]], dim=1)
        vc_e_prev = torch.cat([z_v, vc_e_cur[:, :-1]], dim=1)
        gw_e_prev = torch.cat([z_g, gw_e_cur[:, :-1]], dim=1)  # literal 0 at t=0 (matches has_prev=False!)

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

        rec_char = torch.cat([rec_delta, rec_eng], dim=-1)                 # (B, T, 32)
        I_ln_sub = (rec_char * P["k_ln"])[:, :, None, :].expand(B, T, S, self.n_note).reshape(B, N, self.n_note)

        # Layer 4 & Output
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

        # Fabric 2 (Spelling): Hippocampal DGHopfieldEngram sharp Boltzmann spelling readout!
        qs_e = _norm_div(self.eng_qs(torch.cat([v4_char, v_in_char], dim=-1)))
        if use_ckpt:
            r_eng_sp = checkpoint(self._scan_eng_spell, alpha, E_K, E_occ, E_rec, v_ch_tgt, qs_e, bqs, wrs, ns,
                                  use_reentrant=False)
        else:
            r_eng_sp = self._scan_eng_spell(alpha, E_K, E_occ, E_rec, v_ch_tgt, qs_e, bqs, wrs, ns)

        # Fabric 3: Lightweight Cortical DeltaCMOS M_spell fallback
        wf = torch.ones(B, T, device=dev, dtype=dtype)
        wf[:, 0] = 0.0
        k_sp_cur, q_sp, b_sp, g_sp, hw = self._sp_params(v3_char, v4_char, v_in_char, wf)
        k_sp_prev = torch.cat([torch.zeros(B, 1, self.h_sp, self.dk_sp, device=dev, dtype=dtype), k_sp_cur[:, :-1]], dim=1)
        v_tgt_sp = v_ch_tgt[:, :, None, :].expand(B, T, self.h_sp, self.V)
        if use_ckpt:
            r_sp_raw = checkpoint(lambda k_, u_, q_, b_, g_: m3v1.chunked_delta_rule(k_, u_, q_, b_, g_, chunk=16)[0],
                                  k_sp_prev, v_tgt_sp, q_sp, b_sp, g_sp, use_reentrant=False)
        else:
            r_sp_raw, _ = m3v1.chunked_delta_rule(k_sp_prev, v_tgt_sp, q_sp, b_sp, g_sp, M0=st0["M_sp"], chunk=16)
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


# ------------------------------------------------------------------------------------ Stepper & Full Gauntlet M3 v2 Eval
class NativeStepperV2:
    def __init__(self, net, B, dev, temp=an.ANSWER_TEMP, S_rate=4):
        self.net, self.B, self.dev, self.temp, self.S_rate = net, B, dev, temp, S_rate
        with torch.no_grad():
            self.P = net.physical(torch.float32)
            self.st = net.start(B, dtype=torch.float32)

    @torch.no_grad()
    def feed(self, ch, mask=None):
        S = self.S_rate
        new = self.net.char(self.st, ch, S, CHAR_S / S, self.P)
        if mask is not None:
            new = {k: torch.where(mask.view(-1, *([1] * (t.dim() - 1))), t, self.st[k]) for k, t in new.items()}
        self.st = new

    @torch.no_grad()
    def silence(self, n):
        if n <= 0:
            return
        # Event-driven exact O(1) silence (mathematically identical to calling feed(SIL) n times!)
        self.st["pend"] = self.st["pend"] + int(n)

    @torch.no_grad()
    def logits(self):
        return self.net.logits(self.st)

    def probs(self):
        return torch.softmax(self.logits() / self.temp, dim=-1)


@torch.no_grad()
def eval_m3v2(net, vocab, dev, seed, do_pauses=True, do_60turn=True):
    """Exact remember.py M1/M2/C1/new_subj/T1/T1_new_subj/S1/S2 + NM3-60s (up to 30 min!) + NM3-60t (5 rounds)."""
    net.eval()
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    words = {q["q"]: q["words"] for q in an.all_questions()}
    T_p = [q for q in tests if q["set"] == "new pairing"]
    T_s = [q for q in tests if q["set"] == "new subject"]
    T_f = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]
    T_fs = [q for q in tests if q["set"] == "new subject" and q.get("cat") in tn.FOLLOW]
    mk = lambda B: NativeStepperV2(net, B, dev, an.ANSWER_TEMP)  # noqa: E731

    own_b = rm.char_bits(mk, vocab, [q["q"] for q in T_p], [q["answer"] for q in T_p], dev)
    oth_b = rm.char_bits(mk, vocab, [q["other_subject_q"] for q in T_p], [q["answer"] for q in T_p], dev)
    m1_pct = rm.pct([bo.sum() < bt.sum() for bo, bt in zip(own_b, oth_b)])

    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    got_p = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, gen)
    ctl_p = rm.generate(mk, vocab, [q["other_subject_q"] for q in T_p], dev, gen)
    got_s = rm.generate(mk, vocab, [q["q"] for q in T_s], dev, gen)
    m2 = rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_p, T_p)])
    m2_ctl = rm.pct([an.mentions(a, q["words"]) for a, q in zip(ctl_p, T_p)])
    c1 = rm.real_words_pct(got_p)
    ns = rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_s, T_s)])

    # T1 follow-ups, control, and never-seen follow-ups
    def _run_follow(items, other_key="other_pattern_q"):
        st_f = mk(len(items))
        rm.feed_question(st_f, vocab, [q[other_key] for q in items], dev, 0)
        rm.say(st_f, vocab, dev, gen)
        rm.next_turn(st_f, vocab, [tn.FOLLOW[q["cat"]][q["pattern"]] for q in items], dev)
        ans = [a for a, _ in rm.say(st_f, vocab, dev, gen)]
        return rm.pct([an.mentions(a, q["words"]) for a, q in zip(ans, items)])

    t1 = _run_follow(T_f, "other_pattern_q")
    t1_ctl = _run_follow(T_f, "other_subject_q")
    t1_ns = _run_follow(T_fs, "other_pattern_q")

    # S1, S2 & 60-turn continuous session (16 takes) + engram slot occupancy diagnostic!
    sess = rm.SESSION
    subj = [(i, q) for i, q in enumerate(sess) if q in words]
    n_rds = 5 if do_60turn else 1
    st_s = mk(16)
    rounds = []
    loops_n, tot_ans = 0, 0
    w_r1, f_r1, ex_s1 = [], [], []
    for rd in range(n_rds):
        rd_hits = []
        for ti, q in enumerate(sess):
            w = words.get(q)
            if rd == 0 and ti == 0:
                rm.feed_question(st_s, vocab, [q] * 16, dev, 0)
            else:
                rm.next_turn(st_s, vocab, [q] * 16, dev)
            outs = rm.say(st_s, vocab, dev, gen)
            if rd == 0:
                ex_s1.append(dict(q=q, said=outs[0][0]))
            for a, fin in outs:
                if rd == 0:
                    tot_ans += 1
                    if rm.loops(a):
                        loops_n += 1
                    w_r1.append(a); f_r1.append(fin)
                if w:
                    rd_hits.append(an.mentions(a, w))
        rounds.append(rm.pct(rd_hits))

    eng_occ_mean = round(float(st_s.st["E_occ"].mean()), 3)
    eng_active_slots = round(float((st_s.st["E_occ"] > 0.25).float().sum(dim=-1).mean()), 1)

    fr_hits = []
    for _, q in subj:
        ans = rm.generate(mk, vocab, [q] * 16, dev, gen)
        fr_hits.extend([an.mentions(a, words[q]) for a in ans])
    s2_in, s2_fr = rounds[0], rm.pct(fr_hits)

    res = dict(
        M1=m1_pct, M2=m2, M2_ctrl=m2_ctl, C1=c1, new_subj=ns,
        T1=t1, T1_ctrl=t1_ctl, T1_new_subj=t1_ns,
        S2_in=s2_in, S2_fresh=s2_fr, S2_ratio=round(100.0 * s2_in / max(1e-6, s2_fr), 1),
        loops=round(100.0 * loops_n / max(1, tot_ans), 2),
        S1_words=rm.real_words_pct(w_r1), S1_fin=rm.pct(f_r1),
        rounds_60turn=rounds,
        engram_diag=dict(mean_occ=eng_occ_mean, active_slots_of_96=eng_active_slots),
        session_examples=ex_s1,
        new_subj_examples=[dict(q=q["q"], words=q["words"], said=a) for q, a in zip(T_s[:10], got_s[:10])],
    )

    if do_pauses:
        pauses = {}
        for ps in (0, 1, 5, 20, 60, 1800):
            g_p = torch.Generator(device=dev).manual_seed(9100 + seed)
            ans_p = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, g_p, sil=int(round(ps / CHAR_S)))
            pauses[f"{ps}s"] = rm.pct([an.mentions(a, q["words"]) for a, q in zip(ans_p, T_p)])
            print(f"    [M3v2 pause {ps:4d}s] M2={pauses[f'{ps}s']}%", flush=True)
        res["pauses"] = pauses
    return res


def ckpt_path(stage, seed, rev="v2a"):
    tag = "" if rev == "v2a" else f"_{rev}"
    return WORK / f"native_hybrid{tag}_{stage}_s{seed}.pt"


def out_dir(rev="v2a"):
    return OUT if rev == "v2a" else (HERE / "results" / "native_memory" / f"m3_{rev}")


def build_net(V, seed, dev, width=236, rev="v2a"):
    if rev == "v2b":
        # v2b: bounded [0,1] RC recency + sharp DG tau>=14 + K_eng=64 + 4-head M_spell (Dk=40)
        return HybridMemoryCMOSLM(V, seed, dev, width=width, h_ctx=4, dk_ctx=32, dv_ctx=32,
                                  h_sp=4, dk_sp=40, k_eng=64, de_eng=32, dv_eng=16, rev="v2b")
    if rev == "v2c":
        # v2c: exact v2a sparse-population DG (K_eng=96, free tau in [3,20], init 8.0) + bounded [0,1] RC recency + zero ATP choke + 4-head M_spell (Dk=32)!
        return HybridMemoryCMOSLM(V, seed, dev, width=width, h_ctx=4, dk_ctx=32, dv_ctx=32,
                                  h_sp=4, dk_sp=32, k_eng=96, de_eng=32, dv_eng=16, rev="v2c")
    return HybridMemoryCMOSLM(V, seed, dev, width=width, rev="v2a")


def train_stage(net, stage, seed, dev, updates, lr0, chunk, rev="v2a"):
    rm.set_data(stage)
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    tr, held = rm.records(vocab)
    mt, mh = rm.TURNS_SHAPE[stage]
    runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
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
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ck = ckpt_path(stage, seed, rev=rev)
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
            print(f"  [M3{rev} resume] loaded {ck.name} at upd {start_u}/{updates}", flush=True)
    print(f"[M3{rev} HybridMemoryCMOSLM {stage} s{seed}] active_params={net.active_trainable_count():,} upd={start_u}->{updates} lr={lr0} chunk={chunk}", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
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
            print(f"  {time.strftime('%H:%M:%S')} upd {u+1:4d}/{updates} bpc={bm:.4f} "
                  f"{(time.perf_counter()-t0)/done_n:.2f}s/upd peak={torch.cuda.max_memory_allocated()/2**30 if dev=='cuda' else 0:.2f}GB", flush=True)
        if (u + 1) in (updates // 2, updates) or (u + 1) % 250 == 0:
            if (u + 1) in (updates // 2, updates):
                hb = ly.held_bits_chunked(net, held, dev, NL, chunk=min(16, chunk))
                hist.append(dict(update=u + 1, held_out_bits=round(float(hb), 4)))
                print(f"  held_out_bits @ upd {u+1}: {hb:.4f}", flush=True)
            tmp = ck.with_suffix(".tmp")
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), W=net.W, seed=seed, stage=stage, upd=u + 1, history=hist), tmp)
            tmp.replace(ck)
    return dict(updates=updates, seconds=round(time.perf_counter() - t0, 1),
                sec_per_update=round((time.perf_counter() - t0) / updates, 3), history=hist)


def selftest(dev, rev="v2b"):
    print(f"=== native_mem_lm_v2.py selftest (rev={rev}) ===", flush=True)
    V = 73
    net = HybridMemoryCMOSLM(V, 1, dev, width=48, h_ctx=2, dk_ctx=12, dv_ctx=16, h_sp=2, dk_sp=16, k_eng=24, de_eng=16, dv_eng=12, rev=rev)
    x = torch.randint(0, V, (2, 42), device=dev)
    x[:, 7:12] = -1; x[:, 24:31] = -1  # silences!
    y = torch.randint(0, V, (2, 42), device=dev)
    m = (x >= 0).float()

    # 1. Exact parallel vs character-by-character parity (including silences, elapsed-time dt, & bounded rec!)
    with torch.no_grad():
        xc, k_sil, yc, mc = l2_dt.compress(x, y, m)
        lg_par, _ = net.forward_parallel_dt(xc, k_sil, 2, CHAR_S / 2, dtype=torch.float32, use_ckpt=False)
        P = net.physical(torch.float32)
        st = net.start(2, dtype=torch.float32)
        lgs = [[] for _ in range(2)]
        for t in range(x.shape[1]):
            st = net.char(st, x[:, t], 2, CHAR_S / 2, P)
            cur = net.logits(st)
            for b in range(2):
                if int(x[b, t]) >= 0:
                    lgs[b].append(cur[b])
        d_lm = 0.0
        for b in range(2):
            lb = torch.stack(lgs[b], 0)
            d_lm = max(d_lm, float((lg_par[b, :lb.shape[0]] - lb).abs().max()))
        rec_max = float(st["E_rec"].max())
        # 2. Exact 0.00e+00 drift over 3,000 silent ticks (60 s)!
        st_before = {k: v.clone() for k, v in st.items()}
        sp = NativeStepperV2(net, 2, dev)
        sp.st = {k: v.clone() for k, v in st.items()}
        sp.silence(3000)
        d_sil = max(float((sp.st[k] - st_before[k]).abs().max()) for k in ("M_ctx", "M_sp", "E_K", "E_Vc", "E_Vch", "E_occ", "E_rec", "v3", "v4"))

    bits, reg = net.seq_loss(x, y, m, 2, CHAR_S / 2, with_reg=True)
    (bits + reg).backward()
    g_ctx = float(net.ctx_k.weight.grad.abs().max())
    g_eng = float(net.eng_k.weight.grad.abs().max())
    g_pdg = float(net.eng_P.grad.abs().max())
    g_sp = float(net.sp_k.weight.grad.abs().max())
    g_dt = float(net.dt_gain.grad.abs().max())
    print(f"  [check 1] fp32 step_vs_par={d_lm:.2e}  60s_silence_drift={d_sil:.2e}  E_rec_max={rec_max:.4f}", flush=True)
    print(f"  [check 2] grads: ctx={g_ctx:.2e}  eng={g_eng:.2e}  P_dg={g_pdg:.2e}  sp={g_sp:.2e}  dt={g_dt:.2e}", flush=True)
    assert d_lm < 1e-4 and d_sil == 0.0 and min(g_ctx, g_eng, g_pdg, g_sp, g_dt) > 0
    if rev in ("v2b", "v2c"):
        assert rec_max <= 1.0 + 1e-5, f"E_rec exceeded 1.0: {rec_max}"

    # 3. Full-size W=236 active params + real 1-update speed & VRAM check on turns & turns12!
    full = build_net(V, 1, dev, width=236, rev=rev)
    ap = full.active_trainable_count()
    print(f"  [check 3] full W=236 ({rev}) active_trainable={ap:,} (L2 ref: 2,087,054)", flush=True)
    if dev == "cuda":
        for label, B_c, T_c in [("turns chunk=64 T=140", 64, 140), ("turns chunk=32 T=140", 32, 140), ("turns12 chunk=16 T=620", 16, 620), ("turns12 chunk=8 T=620", 8, 620)]:
            torch.cuda.reset_peak_memory_stats()
            full.train()
            xb = torch.randint(0, V, (B_c, T_c), device=dev)
            yb = torch.randint(0, V, (B_c, T_c), device=dev)
            mb = torch.ones(B_c, T_c, device=dev)
            try:
                t0 = time.perf_counter()
                b_, r_ = full.seq_loss(xb, yb, mb, 4, CHAR_S / 4, with_reg=True)
                (b_ + r_).backward()
                torch.cuda.synchronize()
                sec = time.perf_counter() - t0
                full.zero_grad(set_to_none=True)
                print(f"  [bench] {label:24s}: chunk={sec:.2f}s  est_B128={sec*(128/B_c):.2f}s/upd  peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  [bench] {label:24s}: OOM", flush=True)
    print("ALL PASS", flush=True)


def digest(rev="v2b"):
    od = out_dir(rev)
    print(f"=== GAUNTLET M3 {rev} DIGEST (HybridMemoryCMOSLM: DeltaCMOS + DGHopfieldEngram + dt, ZERO TOKEN RING) ===")
    for s in (1, 2, 3):
        p = od / f"m3{rev}_HybridMemoryCMOSLM_s{s}.json"
        if not p.exists():
            p = od / f"m3v2_HybridMemoryCMOSLM_s{s}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        for stg in ("turns", "turns12"):
            if stg in r["stages"]:
                e = r["stages"][stg]["eval"]
                p60 = e.get("pauses", {}).get("60s", "-")
                p1800 = e.get("pauses", {}).get("1800s", "-")
                r60 = e.get("rounds_60turn", [])
                r5 = r60[-1] if len(r60) >= 5 else "-"
                print(f"  s{s} {stg:7s} ({r['active_trainable']:,}p): M1={e['M1']}% M2={e['M2']}%({e['M2_ctrl']}) "
                      f"C1={e['C1']}% NS={e['new_subj']}% T1={e['T1']}%({e['T1_ctrl']}) "
                      f"S1={e['S1_words']}/{e['S1_fin']} S2={e['S2_ratio']}% loops={e['loops']}% "
                      f"| 60s={p60}% 30m={p1800}% 60t_r5={r5}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "all", "eval", "digest"])
    ap.add_argument("--rev", choices=["v2a", "v2b", "v2c"], default="v2a")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--width", type=int, default=236)
    ap.add_argument("--chunk-t", type=int, default=32)
    ap.add_argument("--chunk-t12", type=int, default=8)
    ap.add_argument("--gpu-mem-gb", type=float, default=4.5)
    o = ap.parse_args()
    if o.cmd == "digest":
        digest(o.rev)
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        if dev == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        selftest(dev, rev=o.rev)
        return

    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    net = build_net(vocab.size, o.seed, dev, width=o.width, rev=o.rev)
    od = out_dir(o.rev)
    tag = "v2" if o.rev == "v2a" else o.rev
    if o.cmd == "eval":
        sv = torch.load(ckpt_path("turns12", o.seed, rev=o.rev), map_location=dev, weights_only=False)
        net.load_state_dict(sv["model"])
        ev = eval_m3v2(net, vocab, dev, o.seed, do_pauses=True, do_60turn=True)
        od.mkdir(parents=True, exist_ok=True)
        (od / f"m3{tag}_HybridMemoryCMOSLM_s{o.seed}_eval.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in ev.items() if "examples" not in k}, indent=1), flush=True)
        return

    res = dict(arm="HybridMemoryCMOSLM", rev=o.rev, seed=o.seed, W=o.width, active_trainable=net.active_trainable_count(), stages={})
    st1 = train_stage(net, "turns", o.seed, dev, 1750, 0.02, o.chunk_t, rev=o.rev)
    st1["eval"] = eval_m3v2(net, vocab, dev, o.seed, do_pauses=False, do_60turn=False)
    res["stages"]["turns"] = st1
    od.mkdir(parents=True, exist_ok=True)
    (od / f"m3{tag}_HybridMemoryCMOSLM_s{o.seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    e1 = st1["eval"]
    print(f"[M3{tag} turns s{o.seed}] M1={e1['M1']}% M2={e1['M2']}% NS={e1['new_subj']}% "
          f"T1={e1['T1']}% S2={e1['S2_in']}/{e1['S2_fresh']}({e1['S2_ratio']}%) loops={e1['loops']}% "
          f"eng_slots={e1['engram_diag']['active_slots_of_96']}/{net.k_eng}", flush=True)

    st2 = train_stage(net, "turns12", o.seed, dev, 350, 0.005, o.chunk_t12, rev=o.rev)
    st2["eval"] = eval_m3v2(net, vocab, dev, o.seed, do_pauses=True, do_60turn=True)
    res["stages"]["turns12"] = st2
    (od / f"m3{tag}_HybridMemoryCMOSLM_s{o.seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    e2 = st2["eval"]
    print(f"[M3{tag} turns12 s{o.seed} DONE] M1={e2['M1']}% M2={e2['M2']}% NS={e2['new_subj']}% C1={e2['C1']}% "
          f"T1={e2['T1']}% T1_ns={e2['T1_new_subj']}% S1={e2['S1_words']}/{e2['S1_fin']} "
          f"S2={e2['S2_in']}/{e2['S2_fresh']}({e2['S2_ratio']}%) loops={e2['loops']}% "
          f"60s={e2['pauses']['60s']}% 30m={e2['pauses']['1800s']}% 60turn={e2['rounds_60turn']} "
          f"eng_slots={e2['engram_diag']['active_slots_of_96']}/{net.k_eng}", flush=True)


if __name__ == "__main__":
    main()
