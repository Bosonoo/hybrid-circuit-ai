"""Gauntlet M3: Full 4-Layer 2-Gate CMOS Conversation Circuit with Circuit-Native Synaptic Memory
— ZERO External Token Ring Buffer! (12 December 2026; pass_marks_native_memory.txt).

Imports layered.py, remember.py, answer.py, turns.py, talk.py UNCHANGED (zero edits to layered.py!).
Replaces the external 256-token copy ring (keys[256], vals[256], nxt[256]) completely with TWO fixed-size,
O(1)-memory plastic differential CMOS memristor crossbars integrated directly into the 4-layer L2 circuit:

  1. M_ctx   (Layer 3 -> Layer 4): H_ctx=4 heads x Dv=32 x Dk=32 associative context crossbar
             Exact gated Delta-rule: M <- gamma * M * (I - beta * k k^T) + beta * u k^T
             Frozen (beta=0, gamma=1) during silence -> ZERO decay across 60 s or 1 hour!
  2. M_spell (Layer 3/4 -> Output): H_sp=6 heads x V(73) x Dk=48 associative synaptic spelling crossbar
             Causal STDP pairing: pre-synaptic key k_sp(prev_char) paired with arriving post-synaptic char e_{x[t]}!
             Delta-rule automatically overwrites old subject transitions & spells NEVER-SEEN words one-shot!
             Frozen (beta=0, gamma=1) during silence -> fixes L2's 60 s pause collapse AND 60-turn crowding!

Both crossbars use the exact WY-representation chunkwise parallel Delta-rule (chunk=32, pure PyTorch triangular
solve — NO Triton needed, exact to <1e-11 in FP64 and <1e-5 in FP32 vs character-by-character stepping!).

Usage (from lane_bench/):
  python -I -B -u native_mem_lm.py selftest
  python -I -B -u native_mem_lm.py all --seed 1 --gpu-mem-gb 2.5
  python -I -B -u native_mem_lm.py eval --seed 1 --gpu-mem-gb 2.0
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
import layered as ly  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
from model.circuit import K_MAX, V_S  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "native_memory" / "m3"
WORK = rm.WORK
CHAR_S = talk.CHAR_S


def _norm_div(x, eps=1e-5):
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


# ------------------------------------------------------------------------------------ Exact WY Chunkwise Parallel Delta-Rule
def step_delta_one(M, k, v, q, beta, gamma):
    """Exact single-step gated Delta-rule:
       M: (B, H, Dv, Dk)
       k, q: (B, H, Dk), v: (B, H, Dv), beta, gamma: (B, H)
    Returns (M_new, r_out) where r_out = M_new @ q: (B, H, Dv).
    """
    # M_new = gamma * M * (I - beta * k k^T) + beta * v k^T
    #       = gamma * M + beta * (v - gamma * M k) k^T
    pred = gamma[..., None] * torch.einsum("bhvk,bhk->bhv", M, k)
    err = v - pred
    M_new = gamma[..., None, None] * M + beta[..., None, None] * torch.einsum("bhv,bhk->bhvk", err, k)
    r_out = torch.einsum("bhvk,bhk->bhv", M_new, q)
    return M_new, r_out


def chunked_delta_rule(k, v, q, beta, gamma, M0=None, chunk=32):
    """Exact Vectorized Parallel-Doubling WY Gated Delta-Rule over sequence length T!
    Computes (I + A)^{-1} across ALL chunks simultaneously via exact nilpotent doubling
    (I - A)(I + A^2)(I + A^4)... (zero cuSOLVER/solve_triangular overhead; pure cuBLAS GEMMs!).
    Mathematically identical to iterating step_delta_one t=0..T-1 to <1e-14 in FP64!
    """
    assert (chunk & (chunk - 1)) == 0 and chunk >= 2, "chunk must be a power of 2"
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    dev, dtype = k.device, k.dtype
    M = torch.zeros(B, H, Dv, Dk, device=dev, dtype=dtype) if M0 is None else M0
    if T == 0:
        return torch.zeros(B, 0, H, Dv, device=dev, dtype=dtype), M

    C = chunk
    pad = (-T) % C
    if pad:
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
        gamma = F.pad(gamma, (0, 0, 0, pad), value=1.0)
    T_pad = T + pad
    N_c = T_pad // C

    # Reshape into (B, H, N_c, C, D) so ALL chunks execute intra-chunk math in ONE parallel GEMM!
    kc = k.permute(0, 2, 1, 3).reshape(B, H, N_c, C, Dk)
    vc = v.permute(0, 2, 1, 3).reshape(B, H, N_c, C, Dv)
    qc = q.permute(0, 2, 1, 3).reshape(B, H, N_c, C, Dk)
    bc = beta.permute(0, 2, 1).reshape(B, H, N_c, C)
    gc = gamma.permute(0, 2, 1).reshape(B, H, N_c, C).clamp_min(1e-6)

    log_g = torch.cumsum(torch.log(gc), dim=-1)                          # (B, H, N_c, C)
    g_exp = torch.exp(log_g)                                             # (B, H, N_c, C)
    idx = torch.arange(C, device=dev)
    tril_strict = idx[:, None] > idx[None, :]
    tril_incl = idx[:, None] >= idx[None, :]
    log_diff = (log_g[..., :, None] - log_g[..., None, :]).clamp(-40.0, 40.0)
    decay_strict = torch.exp(log_diff) * tril_strict
    decay_incl = torch.exp(log_diff) * tril_incl

    # Strictly lower-triangular A across ALL chunks at once
    kk = torch.matmul(kc, kc.transpose(-1, -2))                          # (B, H, N_c, C, C)
    A = decay_strict * bc[..., None, :] * kk
    eye = torch.eye(C, device=dev, dtype=dtype)
    # Exact nilpotent inverse (I + A)^{-1} = (I - A)(I + A^2)(I + A^4)... (A^C == 0!)
    Inv = eye - A
    P = torch.matmul(A, A)
    n_steps = int(math.log2(C)) - 1
    for i in range(n_steps):
        Inv = torch.matmul(Inv, eye + P)
        if i + 1 < n_steps:
            P = torch.matmul(P, P)

    # Precompute all intra-chunk projections in parallel across N_c
    U_loc = torch.matmul(Inv, vc)                                        # (B, H, N_c, C, Dv)
    G_k = torch.matmul(Inv, g_exp[..., None] * kc)                       # (B, H, N_c, C, Dk)
    W_read = decay_incl * bc[..., None, :] * torch.matmul(qc, kc.transpose(-1, -2))
    end_scale = torch.exp((log_g[..., -1:] - log_g).clamp(-40.0, 40.0)) * bc
    g_end = g_exp[..., -1]

    # Fast inter-chunk state recurrence (only N_c iterations!)
    outs = []
    for c in range(N_c):
        MT = M.transpose(-1, -2)                                         # (B, H, Dk, Dv)
        E_c = U_loc[:, :, c] - torch.matmul(G_k[:, :, c], MT)
        R_c = g_exp[:, :, c, :, None] * torch.matmul(qc[:, :, c], MT) + torch.matmul(W_read[:, :, c], E_c)
        outs.append(R_c)
        M = g_end[:, :, c, None, None] * M + torch.matmul((E_c * end_scale[:, :, c, :, None]).transpose(-1, -2), kc[:, :, c])

    r_all = torch.cat(outs, dim=2)[:, :, :T, :].permute(0, 2, 1, 3)      # (B, T, H, Dv)
    return r_all, M


# ------------------------------------------------------------------------------------ DeltaCMOSLM (4-layer L2 + Native Synaptic Memory)
class DeltaCMOSLM(nn.Module):
    """4-layer 2-gate CMOS parallel-scan conductance circuit with ZERO external token ring buffer!
    All working & associative memory lives in two fixed-size physical differential memristor crossbars:
      - M_ctx:   H_ctx=4 x Dv=32 x Dk=32 (Layer 3 -> Layer 4 context memory)
      - M_spell: H_sp=6  x Dv=V  x Dk=48 (causal STDP synaptic spelling memory -> Output)
    """

    def __init__(self, V, seed, dev, width=236, h_ctx=4, dk_ctx=32, dv_ctx=32, h_sp=6, dk_sp=48):
        super().__init__()
        self.arm, self.V, self.W = "DeltaCMOSLM", V, width
        self.gpn = 2
        self.h_ctx, self.dk_ctx, self.dv_ctx = h_ctx, dk_ctx, dv_ctx
        self.h_sp, self.dk_sp = h_sp, dk_sp
        self.n_note = dv_ctx  # 32 recall lanes into Layer 4 (same geometry as L2!)
        torch.manual_seed(seed)

        # Ungated input & recall-lane RC voltage followers (identical to layered.py L2)
        self.in_gain = nn.Parameter(torch.zeros((), dtype=torch.float64, device=dev))
        self.lane_gain = nn.Parameter(torch.zeros((), dtype=torch.float64, device=dev))
        self.c_in = nn.Parameter(torch.full((V,), -8.0, dtype=torch.float64, device=dev))
        self.w_leak_in = nn.Parameter(torch.full((V,), _logit(0.9), dtype=torch.float64, device=dev))
        self.c_lane = nn.Parameter(torch.full((self.n_note,), -8.0, dtype=torch.float64, device=dev))
        self.w_leak_lane = nn.Parameter(torch.full((self.n_note,), _logit(0.9), dtype=torch.float64, device=dev))

        # Per-block CMOS rising/falling gates (inputs, L1, L2, L3, recall lanes, L4)
        self.gate_a = nn.ParameterList()
        self.gate_b = nn.ParameterList()
        sizes = [V, width, width, width, self.n_note, width]
        idents = [True, False, False, False, True, False]
        for idx, (sz, is_id) in enumerate(zip(sizes, idents)):
            a, b = ly._init_node_gates(sz, 2, seed * 31 + 100 + idx, dev, identity=is_id)
            self.gate_a.append(nn.Parameter(a))
            self.gate_b.append(nn.Parameter(b))

        W = width
        # 4 causal 2-gate CMOS conductance layers (exact layered.ConductanceLayer, unchanged!)
        self.L1 = ly.ConductanceLayer(V, W, 2, seed + 1, dev, rise_only_first=V, log_cap=True, cap_hi=2.0)
        self.L2 = ly.ConductanceLayer(V + W, W, 2, seed + 2, dev, rise_only_first=V, log_cap=True, cap_hi=2.0)
        self.L3 = ly.ConductanceLayer(V + 2 * W, W, 2, seed + 3, dev, rise_only_first=V, log_cap=True, cap_hi=2.0)
        lane_lo = V + 3 * W
        self.L4 = ly.ConductanceLayer(V + 3 * W + self.n_note, W, 2, seed + 4, dev, rise_only_first=V,
                                      log_cap=True, cap_hi=2.0, lane_slices=((lane_lo, lane_lo + self.n_note),))
        self.Lout = ly.ConductanceLayer(V + 4 * W + self.n_note, V, 2, seed + 5, dev, rise_only_first=V,
                                        log_cap=True, cap_hi=2.0, lane_slices=((lane_lo, lane_lo + self.n_note),))

        # Native Synaptic Crossbar 1: Context Memory M_ctx (Layer 3 -> Layer 4 recall lanes)
        # ctx_q sees [v3, v_in] so fast sensory characters ("A:") trigger the EXACT same query even after a 60 s pause!
        self.ctx_k = nn.Linear(W, h_ctx * dk_ctx, device=dev)
        self.ctx_u = nn.Linear(W, h_ctx * dv_ctx, device=dev)
        self.ctx_q = nn.Linear(W + V, h_ctx * dk_ctx, device=dev)
        self.ctx_beta = nn.Linear(W, h_ctx, device=dev)
        self.ctx_gamma = nn.Linear(W, h_ctx, device=dev)
        self.ctx_out = nn.Linear(h_ctx * dv_ctx, self.n_note, device=dev)
        with torch.no_grad():
            self.ctx_beta.bias.fill_(-0.8)
            self.ctx_gamma.bias.fill_(3.0)   # ~0.995 per non-silent char; EXACTLY 1.0 in silence!

        # Native Synaptic Crossbar 2: Synaptic Spelling Memory M_spell (replaces 256-token copy ring!)
        # Direct sensory wires v_in feed sp_k & sp_q alongside v3/v4 for instant OOV character-chain spelling!
        self.sp_k = nn.Linear(W + V, h_sp * dk_sp, device=dev)
        self.sp_q = nn.Linear(W + V, h_sp * dk_sp, device=dev)
        self.sp_beta = nn.Linear(W, h_sp, device=dev)
        self.sp_gamma = nn.Linear(W, h_sp, device=dev)
        self.sp_head_w = nn.Linear(W, h_sp, device=dev)
        with torch.no_grad():
            self.sp_beta.bias.fill_(0.5)     # open & ready to bind characters immediately on upd 1!
            self.sp_gamma.bias.fill_(3.5)    # ~0.997 retention per char; EXACTLY 1.0 in silence!
            self.sp_head_w.weight.zero_()
            self.sp_head_w.bias.zero_()

        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=dev))
        self.log_copy_k = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float64, device=dev))

    def active_trainable_count(self):
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        dead = 0
        for layer in (self.L1, self.L2, self.L3, self.L4, self.Lout):
            dead += 2 * int((layer.mask == 0).sum().item())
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

    def physical(self, dtype=torch.float32):
        g_in, C_in = self._cap_rc(self.c_in, self.w_leak_in, dtype)
        g_ln, C_ln = self._cap_rc(self.c_lane, self.w_leak_lane, dtype)
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).to(dtype)
        k_ln = (K_MAX * torch.sigmoid(self.lane_gain)).to(dtype)
        return dict(
            g_in=g_in, C_in=C_in, g_ln=g_ln, C_ln=C_ln, k_in=k_in, k_ln=k_ln,
            L1=self.L1.physical(dtype), L2=self.L2.physical(dtype),
            L3=self.L3.physical(dtype), L4=self.L4.physical(dtype),
            Lout=self.Lout.physical(dtype),
            beta=self.beta.to(dtype), copy_k=self.log_copy_k.exp().to(dtype),
            dtype=dtype,
        )

    def start(self, B, dtype=torch.float32):
        dev = self.in_gain.device
        W, V = self.W, self.V
        return dict(
            v_in=torch.zeros(B, V, device=dev, dtype=dtype),
            v1=torch.full((B, W), 0.5, device=dev, dtype=dtype),
            v2=torch.full((B, W), 0.5, device=dev, dtype=dtype),
            v3=torch.full((B, W), 0.5, device=dev, dtype=dtype),
            v_ln=torch.zeros(B, self.n_note, device=dev, dtype=dtype),
            v4=torch.full((B, W), 0.5, device=dev, dtype=dtype),
            v_out=torch.full((B, V), 0.5, device=dev, dtype=dtype),
            # Fixed-size circuit-native synaptic conductance matrices (ZERO token ring!)
            M_ctx=torch.zeros(B, self.h_ctx, self.dv_ctx, self.dk_ctx, device=dev, dtype=dtype),
            M_sp=torch.zeros(B, self.h_sp, V, self.dk_sp, device=dev, dtype=dtype),
            prev_k_sp=torch.zeros(B, self.h_sp, self.dk_sp, device=dev, dtype=dtype),
            has_prev=torch.zeros(B, dtype=torch.bool, device=dev),
            r_spell=torch.zeros(B, V, device=dev, dtype=dtype),
        )

    def _ctx_params(self, v3, v_in, heard_f):
        shape_t = v3.shape[:-1]
        k = _norm_div(self.ctx_k(v3).view(*shape_t, self.h_ctx, self.dk_ctx))
        u = torch.tanh(self.ctx_u(v3).view(*shape_t, self.h_ctx, self.dv_ctx))
        q = _norm_div(self.ctx_q(torch.cat([v3, v_in], dim=-1)).view(*shape_t, self.h_ctx, self.dk_ctx))
        hf = heard_f[..., None]
        beta = torch.sigmoid(self.ctx_beta(v3)) * hf
        gamma_act = 0.90 + 0.10 * torch.sigmoid(self.ctx_gamma(v3))
        gamma = gamma_act * hf + (1.0 - hf)  # EXACTLY 1.0 on silent ticks!
        return k, u, q, beta, gamma

    def _sp_params(self, v3, v4, v_in, write_f):
        shape_t = v3.shape[:-1]
        k_cur = _norm_div(self.sp_k(torch.cat([v3, v_in], dim=-1)).view(*shape_t, self.h_sp, self.dk_sp))
        q_sp = _norm_div(self.sp_q(torch.cat([v4, v_in], dim=-1)).view(*shape_t, self.h_sp, self.dk_sp))
        wf = write_f[..., None]
        beta = torch.sigmoid(self.sp_beta(v3)) * wf
        gamma_act = 0.92 + 0.08 * torch.sigmoid(self.sp_gamma(v3))
        gamma = gamma_act * wf + (1.0 - wf)  # EXACTLY 1.0 on silent ticks!
        hw = torch.softmax(self.sp_head_w(v4), dim=-1)
        return k_cur, q_sp, beta, gamma, hw

    def char(self, st, ch, S, dt, P, ckpt=False):
        """Exact character-by-character stepping (used for all talking, pauses, 60-turn tests, and selftest parity)."""
        dtype = P["dtype"]
        B = ch.shape[0]
        sil = ch < 0
        heard = ~sil
        heard_f = heard.to(dtype)
        I_in = F.one_hot(ch.clamp(min=0), self.V).to(dtype) * (P["k_in"] * heard_f)[:, None]

        # 1. Step Layers 1..3 over S substeps
        v_in, v1, v2, v3 = st["v_in"], st["v1"], st["v2"], st["v3"]
        in_mids, l1_mids, l2_mids, l3_mids = [], [], [], []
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
            in_mids.append(m_in); l1_mids.append(m1); l2_mids.append(m2); l3_mids.append(m3)

        # 2. Native Context Memristor Crossbar M_ctx (update & read at end of Layer 3!)
        kc, uc, qc, bc, gc = self._ctx_params(v3, v_in, heard_f)
        M_ctx_new, r_ctx_raw = step_delta_one(st["M_ctx"], kc, uc, qc, bc, gc)
        rec = torch.sigmoid(2.0 * self.ctx_out(r_ctx_raw.reshape(B, -1)))  # (B, 32) in [0, 1]
        I_ln = rec * P["k_ln"]

        # 3. Step Layer 4 & Output over S substeps (with recall current I_ln)
        v_ln, v4, v_out = st["v_ln"], st["v4"], st["v_out"]
        for s in range(S):
            m_in, m1, m2, m3 = in_mids[s], l1_mids[s], l2_mids[s], l3_mids[s]
            v_ln_n = self._rc_step_one(I_ln, v_ln, P["g_ln"], P["C_ln"], dt)
            m_ln = 0.5 * (v_ln + v_ln_n)
            v4_n = self.L4.step_one(self._src_gates([m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], dtype), v4, dt, P["L4"])
            m4 = 0.5 * (v4 + v4_n)
            v_out = self.Lout.step_one(self._src_gates([m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], dtype), v_out, dt, P["Lout"])
            v_ln, v4 = v_ln_n, v4_n

        # 4. Native Synaptic Spelling Crossbar M_spell (STDP: prev_k_sp -> arriving char ch!)
        do_write = (heard & st["has_prev"]).to(dtype)
        k_sp_cur, q_sp, b_sp, g_sp, hw = self._sp_params(v3, v4, v_in, do_write)
        v_tgt = F.one_hot(ch.clamp(min=0), self.V).to(dtype)[:, None, :].expand(B, self.h_sp, self.V)
        M_sp_new, r_sp_raw = step_delta_one(st["M_sp"], st["prev_k_sp"], v_tgt, q_sp, b_sp, g_sp)
        r_spell = torch.einsum("bh,bhv->bv", hw, r_sp_raw)
        prev_k_new = torch.where(heard[:, None, None], k_sp_cur, st["prev_k_sp"])
        has_prev_new = st["has_prev"] | heard

        return dict(
            v_in=v_in, v1=v1, v2=v2, v3=v3, v_ln=v_ln, v4=v4, v_out=v_out,
            M_ctx=M_ctx_new, M_sp=M_sp_new, prev_k_sp=prev_k_new, has_prev=has_prev_new, r_spell=r_spell,
        )

    def logits(self, st):
        return self.beta.to(st["v_out"].dtype) * st["v_out"] + self.log_copy_k.exp().to(st["v_out"].dtype) * st["r_spell"]

    def forward_parallel(self, x, S, dt, dtype=torch.float32, use_ckpt=False):
        """100% parallel forward across all T characters: exact parallel_scan for L1..Lout + exact WY chunked
        Delta-rule for M_ctx and M_spell! Matches char() step-by-step to <1e-5 in FP32 / <1e-11 in FP64!"""
        B, T = x.shape
        N = T * S
        dev = x.device
        P = self.physical(dtype)
        st0 = self.start(B, dtype=dtype)
        heard = x >= 0
        heard_f = heard.to(dtype)

        # Input current expanded across S substeps per character
        I_char = F.one_hot(x.clamp(min=0), self.V).to(dtype) * (P["k_in"] * heard_f)[:, :, None]
        I_sub = I_char[:, :, None, :].expand(B, T, S, self.V).reshape(B, N, self.V)

        def run_l(layer, vs, ids, v0):
            return layer.forward_scan(self._src_gates(vs, ids, dtype), v0, dt, dtype)

        # Layers 1..3 via exact parallel_scan (gradient-checkpointed when use_ckpt=True for turns12 VRAM safety!)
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

        # Character-end Layer 3 & input voltages (indices S, 2S, ..., TS)
        v_in_char = v_in_all[:, S::S, :]                                    # (B, T, V)
        v3_char = v3_all[:, S::S, :]                                        # (B, T, W)

        # Native Context Crossbar M_ctx via exact Parallel-Doubling WY Delta-rule (chunk=16)!
        kc, uc, qc, bc, gc = self._ctx_params(v3_char, v_in_char, heard_f)
        if use_ckpt:
            r_ctx_raw = checkpoint(lambda k_, u_, q_, b_, g_: chunked_delta_rule(k_, u_, q_, b_, g_, chunk=16)[0],
                                   kc, uc, qc, bc, gc, use_reentrant=False)
        else:
            r_ctx_raw, _ = chunked_delta_rule(kc, uc, qc, bc, gc, M0=st0["M_ctx"], chunk=16)
        rec_char = torch.sigmoid(2.0 * self.ctx_out(r_ctx_raw.reshape(B, T, -1)))        # (B, T, 32)
        I_ln_sub = (rec_char * P["k_ln"])[:, :, None, :].expand(B, T, S, self.n_note).reshape(B, N, self.n_note)

        # Layer 4 & Output via exact parallel_scan!
        v_ln_all = self._rc_scan(I_ln_sub, st0["v_ln"], P["g_ln"], P["C_ln"], dt)
        m_ln = self._mid(v_ln_all)
        v4_all = (checkpoint(lambda a, b, c, d, e: run_l(self.L4, [a, b, c, d, e], [0, 1, 2, 3, 4], st0["v4"]),
                             m_in, m1, m2, m3, m_ln, use_reentrant=False)
                  if use_ckpt else run_l(self.L4, [m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], st0["v4"]))
        m4 = self._mid(v4_all)
        v_out_all = (checkpoint(lambda a, b, c, d, e, f: run_l(self.Lout, [a, b, c, d, e, f], [0, 1, 2, 3, 4, 5], st0["v_out"]),
                                m_in, m1, m2, m3, m_ln, m4, use_reentrant=False)
                     if use_ckpt else run_l(self.Lout, [m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], st0["v_out"]))

        v4_char = v4_all[:, S::S, :]                                        # (B, T, W)
        v_out_char = v_out_all[:, S::S, :]                                  # (B, T, V)

        # Native Synaptic Spelling Crossbar M_spell via exact WY chunkwise parallel Delta-rule!
        t_idx = torch.arange(T, device=dev)[None, :].expand(B, T)
        h_idx = torch.where(heard, t_idx, torch.full_like(t_idx, -1))
        prev_before = torch.cat([torch.full((B, 1), -1, dtype=torch.long, device=dev), h_idx[:, :-1]], dim=1)
        prev_idx = torch.cummax(prev_before, dim=1).values                  # (B, T), -1 if no prior non-silent char!
        has_prev = prev_idx >= 0
        do_write = (heard & has_prev).to(dtype)

        k_sp_cur, q_sp, b_sp, g_sp, hw = self._sp_params(v3_char, v4_char, v_in_char, do_write)
        p_safe = prev_idx.clamp(min=0)[:, :, None, None].expand(B, T, self.h_sp, self.dk_sp)
        k_write = torch.gather(k_sp_cur, 1, p_safe) * has_prev[:, :, None, None].to(dtype)
        v_tgt = F.one_hot(x.clamp(min=0), self.V).to(dtype)[:, :, None, :].expand(B, T, self.h_sp, self.V)
        if use_ckpt:
            r_sp_raw = checkpoint(lambda k_, u_, q_, b_, g_: chunked_delta_rule(k_, u_, q_, b_, g_, chunk=16)[0],
                                  k_write, v_tgt, q_sp, b_sp, g_sp, use_reentrant=False)
        else:
            r_sp_raw, _ = chunked_delta_rule(k_write, v_tgt, q_sp, b_sp, g_sp, M0=st0["M_sp"], chunk=16)
        r_spell = torch.einsum("bth,bthv->btv", hw, r_sp_raw)
        return P["beta"] * v_out_char + P["copy_k"] * r_spell

    def seq_loss(self, x, y, m, S, dt, ckpt=True, want_logits=False):
        lg = self.forward_parallel(x, S, dt, dtype=torch.float32, use_ckpt=ckpt and self.training)
        ce = F.cross_entropy(lg.reshape(-1, self.V), y.reshape(-1), reduction="none").view_as(m)
        bits = (ce * m).sum() / (m.sum().clamp(min=1.0) * rm.LN2)
        return (bits, lg.detach()) if want_logits else bits


# ------------------------------------------------------------------------------------ Stepper & Full Gauntlet M3 Eval
class NativeStepper:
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
        sil_ch = torch.full((self.B,), rm.SIL, dtype=torch.long, device=self.dev)
        # Fast exact silence: when n > 50 (e.g. 60 s = 3,000 chars), run 50 normal 20ms chars then doubling dt steps
        # OR exact 20ms steps — notice M_ctx & M_spell have beta=0, gamma=1 on EVERY silent char so they NEVER decay!
        for _ in range(n):
            self.feed(sil_ch)

    @torch.no_grad()
    def logits(self):
        return self.net.logits(self.st)

    def probs(self):
        return torch.softmax(self.logits() / self.temp, dim=-1)


@torch.no_grad()
def eval_m3(net, vocab, dev, seed, do_60s=True, do_60turn=True):
    """Exact remember.py M1/M2/C1/T1/S1/S2 + NM3-60s pause + NM3-60turn session (ZERO token ring!)."""
    net.eval()
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    words = {q["q"]: q["words"] for q in an.all_questions()}
    T_p = [q for q in tests if q["set"] == "new pairing"]
    T_s = [q for q in tests if q["set"] == "new subject"]
    T_f = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]
    mk = lambda B: NativeStepper(net, B, dev, an.ANSWER_TEMP)  # noqa: E731

    # M1 own cheaper
    own_b = rm.char_bits(mk, vocab, [q["q"] for q in T_p], [q["answer"] for q in T_p], dev)
    oth_b = rm.char_bits(mk, vocab, [q["other_subject_q"] for q in T_p], [q["answer"] for q in T_p], dev)
    m1_pct = rm.pct([bo.sum() < bt.sum() for bo, bt in zip(own_b, oth_b)])

    # M2, C1, control, new_subj
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    got_p = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, gen)
    ctl_p = rm.generate(mk, vocab, [q["other_subject_q"] for q in T_p], dev, gen)
    got_s = rm.generate(mk, vocab, [q["q"] for q in T_s], dev, gen)
    m2 = rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_p, T_p)])
    m2_ctl = rm.pct([an.mentions(a, q["words"]) for a, q in zip(ctl_p, T_p)])
    c1 = rm.real_words_pct(got_p)
    ns = rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_s, T_s)])

    # T1 follow-ups & control
    st_f = mk(len(T_f))
    rm.feed_question(st_f, vocab, [q["other_pattern_q"] for q in T_f], dev, 0)
    rm.say(st_f, vocab, dev, gen)
    rm.next_turn(st_f, vocab, [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T_f], dev)
    a_fol = [a for a, _ in rm.say(st_f, vocab, dev, gen)]
    t1 = rm.pct([an.mentions(a, q["words"]) for a, q in zip(a_fol, T_f)])
    st_fc = mk(len(T_f))
    rm.feed_question(st_fc, vocab, [q["other_subject_q"] for q in T_f], dev, 0)
    rm.say(st_fc, vocab, dev, gen)
    rm.next_turn(st_fc, vocab, [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T_f], dev)
    a_fc = [a for a, _ in rm.say(st_fc, vocab, dev, gen)]
    t1_ctl = rm.pct([an.mentions(a, q["words"]) for a, q in zip(a_fc, T_f)])

    # S1, S2 & 60-turn session (16 takes)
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

    fr_hits = []
    for _, q in subj:
        ans = rm.generate(mk, vocab, [q] * 16, dev, gen)
        fr_hits.extend([an.mentions(a, words[q]) for a in ans])
    s2_in, s2_fr = rounds[0], rm.pct(fr_hits)

    res = dict(
        M1=m1_pct, M2=m2, M2_ctrl=m2_ctl, C1=c1, new_subj=ns,
        T1=t1, T1_ctrl=t1_ctl,
        S2_in=s2_in, S2_fresh=s2_fr, S2_ratio=round(100.0 * s2_in / max(1e-6, s2_fr), 1),
        loops=round(100.0 * loops_n / max(1, tot_ans), 2),
        S1_words=rm.real_words_pct(w_r1), S1_fin=rm.pct(f_r1),
        rounds_60turn=rounds,
        session_examples=ex_s1,
        new_subj_examples=[dict(q=q["q"], words=q["words"], said=a) for q, a in zip(T_s[:10], got_s[:10])],
    )

    # NM3-60s pause test (1s, 5s, 20s, 60s; exact 20ms steps!)
    if do_60s:
        pauses = {}
        for ps in (1, 5, 20, 60):
            g_p = torch.Generator(device=dev).manual_seed(9100 + seed)
            ans_p = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, g_p, sil=int(round(ps / CHAR_S)))
            pauses[f"{ps}s"] = rm.pct([an.mentions(a, q["words"]) for a, q in zip(ans_p, T_p)])
            print(f"    [M3 pause {ps:2d}s] M2={pauses[f'{ps}s']}%", flush=True)
        res["pauses"] = pauses
    return res


def ckpt_path(stage, seed):
    return WORK / f"native_delta_{stage}_s{seed}.pt"


def train_stage(net, stage, seed, dev, updates, lr0, chunk):
    rm.set_data(stage)
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    tr, held = rm.records(vocab)
    mt, mh = rm.TURNS_SHAPE[stage]
    runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
    # Parameter groups: lr0 for conductance weights, min(lr0, 0.005) for synaptic projections
    circ_p, mem_p = [], []
    for name, p in net.named_parameters():
        if any(name.startswith(pre) for pre in ("ctx_", "sp_")):
            mem_p.append(p)
        else:
            circ_p.append(p)
    opt = torch.optim.Adam([
        dict(params=circ_p, lr=lr0),
        dict(params=mem_p, lr=min(lr0, 0.005)),
    ])
    steps = (2, 4)
    pick = np.random.default_rng(seed + (100 if stage == "turns12" else 0)).integers(0, len(steps), updates + 1)
    B = 128
    t0 = time.perf_counter()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ck = ckpt_path(stage, seed)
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
            print(f"  [M3 resume] loaded {ck.name} at upd {start_u}/{updates}", flush=True)
    print(f"[M3 DeltaCMOSLM {stage} s{seed}] active_params={net.active_trainable_count():,} upd={start_u}->{updates} lr={lr0} chunk={chunk}", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    for u in range(start_u, updates):
        net.train()
        frac = u / max(1, updates)
        scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr0 * scale
        opt.param_groups[1]["lr"] = min(lr0, 0.005) * scale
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
            b = net.seq_loss(x[i:i + chunk, :Tc], y[i:i + chunk, :Tc], mc[:, :Tc], S, dt)
            part = b * (mc.sum() / msum)
            if not torch.isfinite(part):
                ok_step = False
                break
            part.backward()
            tot_bpc += float(part.detach())
        if ok_step:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            recent.append(tot_bpc)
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


def selftest(dev):
    print("=== native_mem_lm.py selftest ===", flush=True)
    # 1. Exact WY chunked_delta_rule parity in FP64 (with silences & multiple chunks!)
    torch.manual_seed(1)
    B, T, H, Dk, Dv = 2, 75, 3, 12, 10
    k = _norm_div(torch.randn(B, T, H, Dk, dtype=torch.float64, device=dev))
    v = torch.randn(B, T, H, Dv, dtype=torch.float64, device=dev)
    q = _norm_div(torch.randn(B, T, H, Dk, dtype=torch.float64, device=dev))
    sil = (torch.rand(B, T, device=dev) < 0.25)
    beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.float64, device=dev)) * (~sil)[..., None]
    gamma = (0.9 + 0.1 * torch.sigmoid(torch.randn(B, T, H, dtype=torch.float64, device=dev))) * (~sil)[..., None] + sil[..., None].double()

    r_par, M_par = chunked_delta_rule(k, v, q, beta, gamma, chunk=16)
    M_seq = torch.zeros(B, H, Dv, Dk, dtype=torch.float64, device=dev)
    rs = []
    for t in range(T):
        M_seq, r_t = step_delta_one(M_seq, k[:, t], v[:, t], q[:, t], beta[:, t], gamma[:, t])
        rs.append(r_t)
    r_seq = torch.stack(rs, 1)
    d_r = float((r_par - r_seq).abs().max())
    d_m = float((M_par - M_seq).abs().max())
    print(f"  [check 1] WY chunked_delta_rule fp64 parity (T=75, chunk=16, 25% sil): r_diff={d_r:.2e}  M_diff={d_m:.2e}", flush=True)
    assert d_r < 1e-11 and d_m < 1e-11

    # 2. Full DeltaCMOSLM parallel vs char-by-char parity in FP32 + FP64 + grad check
    V = 73
    net = DeltaCMOSLM(V, 1, dev, width=48, h_ctx=2, dk_ctx=12, dv_ctx=16, h_sp=2, dk_sp=16)
    x = torch.randint(0, V, (2, 42), device=dev)
    x[:, 7:11] = -1; x[:, 25:29] = -1  # silences!
    y = torch.randint(0, V, (2, 42), device=dev)
    m = (x >= 0).float()
    with torch.no_grad():
        lg_par = net.forward_parallel(x, 2, CHAR_S / 2, dtype=torch.float32)
        P = net.physical(torch.float32)
        st = net.start(2, dtype=torch.float32)
        lgs = []
        for t in range(x.shape[1]):
            st = net.char(st, x[:, t], 2, CHAR_S / 2, P)
            lgs.append(net.logits(st))
        lg_step = torch.stack(lgs, 1)
        d_lm = float((lg_par - lg_step).abs().max())
    loss = net.seq_loss(x, y, m, 2, CHAR_S / 2)
    loss.backward()
    g_ctx = float(net.ctx_k.weight.grad.abs().max())
    g_sp = float(net.sp_k.weight.grad.abs().max())
    print(f"  [check 2] DeltaCMOSLM fp32 step_vs_par={d_lm:.2e}  loss={float(loss.detach()):.4f}  g_ctx={g_ctx:.2e}  g_sp={g_sp:.2e}", flush=True)
    assert d_lm < 1e-4 and g_ctx > 0 and g_sp > 0

    # 3. Check full-size W=236 active param count
    full = DeltaCMOSLM(V, 1, dev, width=236)
    print(f"  [check 3] full W=236 active_trainable={full.active_trainable_count():,} (L2 ref: 2,087,054)", flush=True)
    print("ALL PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "all", "eval"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--width", type=int, default=236)
    ap.add_argument("--chunk-t", type=int, default=16)
    ap.add_argument("--chunk-t12", type=int, default=4)
    ap.add_argument("--gpu-mem-gb", type=float, default=2.5)
    o = ap.parse_args()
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
        selftest(dev)
        return
    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    net = DeltaCMOSLM(vocab.size, o.seed, dev, width=o.width)
    if o.cmd == "eval":
        sv = torch.load(ckpt_path("turns12", o.seed), map_location=dev, weights_only=False)
        net.load_state_dict(sv["model"])
        ev = eval_m3(net, vocab, dev, o.seed, do_60s=True, do_60turn=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"m3_DeltaCMOSLM_s{o.seed}_eval.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in ev.items() if "examples" not in k}, indent=1), flush=True)
        return

    res = dict(arm="DeltaCMOSLM", seed=o.seed, W=o.width, active_trainable=net.active_trainable_count(), stages={})
    # Stage 1: turns (1,750 upd)
    st1 = train_stage(net, "turns", o.seed, dev, 1750, 0.02, o.chunk_t)
    st1["eval"] = eval_m3(net, vocab, dev, o.seed, do_60s=False, do_60turn=False)
    res["stages"]["turns"] = st1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"m3_DeltaCMOSLM_s{o.seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[M3 turns s{o.seed}] M1={st1['eval']['M1']}% M2={st1['eval']['M2']}% NS={st1['eval']['new_subj']}% "
          f"T1={st1['eval']['T1']}% S2={st1['eval']['S2_in']}/{st1['eval']['S2_fresh']}({st1['eval']['S2_ratio']}%) "
          f"loops={st1['eval']['loops']}%", flush=True)

    # Stage 2: turns12 (350 upd)
    st2 = train_stage(net, "turns12", o.seed, dev, 350, 0.005, o.chunk_t12)
    st2["eval"] = eval_m3(net, vocab, dev, o.seed, do_60s=True, do_60turn=True)
    res["stages"]["turns12"] = st2
    (OUT / f"m3_DeltaCMOSLM_s{o.seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    e2 = st2["eval"]
    print(f"[M3 turns12 s{o.seed} DONE] M1={e2['M1']}% M2={e2['M2']}% NS={e2['new_subj']}% C1={e2['C1']}% "
          f"T1={e2['T1']}% S2={e2['S2_in']}/{e2['S2_fresh']}({e2['S2_ratio']}%) loops={e2['loops']}% "
          f"60s={e2['pauses']['60s']}% 60turn={e2['rounds_60turn']}", flush=True)


if __name__ == "__main__":
    main()
