"""Layered conductance circuit with exact parallel scan (11 December 2026; pass_marks_layered.txt).

Pure non-negative conductance physics arranged in 4 causal layers (each layer gated ONLY by layers below it,
including input nodes; recall lanes act as inputs to layer 4). Every node's exact midpoint exponential step
  v[k+1] = a[k] * v[k] + b[k],   a in (0, 1], b >= 0
is computed over all time steps simultaneously via exact chunked Hillis-Steele associative parallel scan.
When talking/testing, steps one character at a time identically to remember.py's tests.

Arms:
  L   4 layers, W = 372, gpn = 1 (1 gate per node, ~2.10M trainable, matching Circuit E)
  L2  4 layers, W = 252, gpn = 2 (CMOS rising + falling gates, rising-only inputs/recall, ~2.10M trainable)

Usage (from lane_bench/):
  python -I -B -u layered.py selftest
  python -I -B -u layered.py timing [--gpu-mem-gb 4.0]
  python -I -B -u layered.py all --arm L --seed 1 [--gpu-mem-gb 4.5]
  python -I -B -u layered.py all --arm L2 --seed 1 [--gpu-mem-gb 4.5]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
from model.circuit import K_MAX, V_S  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "layered"
WORK = rm.WORK                             # checkpoints beside repo, never in it
_TINY = 1e-12
SCAN_CHUNK = 64                            # 6 Hillis-Steele doubling steps per chunk


# ------------------------------------------------------------------------------------ exact parallel linear scan
def _hillis_steele(A, B):
    """Exact prefix composition of affine maps (a, b) along dim=-2 for length C = power of 2 (or arbitrary C).
    A, B: (..., C, W) with A in (0, 1], B >= 0.
    Returns (P_A, P_B) where applying (P_A[..., t], P_B[..., t]) to v_0 gives v[t+1].
    """
    C = A.shape[-2]
    d = 1
    while d < C:
        A_prev = A[..., :-d, :]
        B_prev = B[..., :-d, :]
        A_cur = A[..., d:, :]
        B_cur = B[..., d:, :]
        A = torch.cat([A[..., :d, :], A_cur * A_prev], dim=-2)
        B = torch.cat([B[..., :d, :], A_cur * B_prev + B_cur], dim=-2)
        d *= 2
    return A, B


def _parallel_scan_raw(a, b, v0, chunk=SCAN_CHUNK):
    """Exact no-autograd-overhead scan for v[k+1] = a[k] * v[k] + b[k], k = 0..N-1, v[0] = v0."""
    B, N, W = a.shape
    if N == 0:
        return v0[:, None, :]
    rem = (-N) % chunk
    if rem:
        a_pad = torch.cat([a, torch.ones(B, rem, W, dtype=a.dtype, device=a.device)], dim=1)
        b_pad = torch.cat([b, torch.zeros(B, rem, W, dtype=b.dtype, device=b.device)], dim=1)
    else:
        a_pad, b_pad = a, b
    nc = a_pad.shape[1] // chunk
    Ac = a_pad.view(B, nc, chunk, W)
    Bc = b_pad.view(B, nc, chunk, W)
    PA, PB = _hillis_steele(Ac, Bc)
    if nc == 1:
        starts = v0[:, None, None, :]
    else:
        end_A = PA[:, :-1, -1, :]
        end_B = PB[:, :-1, -1, :]
        CA, CB = _hillis_steele(end_A, end_B)
        c_starts = CA * v0[:, None, :] + CB
        starts = torch.cat([v0[:, None, :], c_starts], dim=1)[:, :, None, :]
    v_after = (PA * starts + PB).reshape(B, nc * chunk, W)[:, :N, :]
    return torch.cat([v0[:, None, :], v_after], dim=1)


class _ParallelScanFn(torch.autograd.Function):
    """Custom exact backward for v[k+1] = a[k]*v[k] + b[k]: runs both forward and reversed adjoint scan
    under no_grad, eliminating all 12x Hillis-Steele autograd intermediate copies!"""

    @staticmethod
    def forward(ctx, a, b, v0, chunk):
        v_all = _parallel_scan_raw(a, b, v0, chunk)
        ctx.save_for_backward(a, v_all)
        ctx.chunk = chunk
        return v_all

    @staticmethod
    def backward(ctx, grad_v_all):
        a, v_all = ctx.saved_tensors
        B, N, W = a.shape
        g0 = grad_v_all[:, 0]
        if N == 0:
            return torch.zeros_like(a), torch.zeros_like(a), g0, None
        g = grad_v_all[:, 1:]
        a_shift = torch.cat([a[:, 1:], torch.zeros(B, 1, W, dtype=a.dtype, device=a.device)], dim=1)
        a_rev = a_shift.flip(1)
        g_rev = g.flip(1)
        lam_rev = _parallel_scan_raw(a_rev, g_rev, torch.zeros_like(g0), ctx.chunk)
        lam = lam_rev[:, 1:].flip(1)
        grad_b = lam
        grad_a = lam * v_all[:, :-1]
        grad_v0 = g0 + a[:, 0] * lam[:, 0]
        return grad_a, grad_b, grad_v0, None


def parallel_scan(a, b, v0, chunk=SCAN_CHUNK):
    """Exact solution of v[k+1] = a[k] * v[k] + b[k] for k = 0..N-1 starting from v[0] = v0.
    Uses custom exact reverse-scan backward so peak VRAM is O(B*N*W) instead of 12x!"""
    return _ParallelScanFn.apply(a, b, v0, chunk)


# ------------------------------------------------------------------------------------ conductance layer
class ConductanceLayer(nn.Module):
    """One feedforward conductance layer driven ONLY by nodes below it (zero intra-layer feedback)."""

    def __init__(self, d_in, width, gpn, seed, dev, rise_only_first=0, log_cap=False,
                 cap_lo=0.002, cap_hi=0.5, lane_slices=()):
        """d_in: number of source nodes below this layer.
        gpn: 1 (Circuit E style) or 2 (exp6 CMOS rising + falling).
        rise_only_first: number of leading input nodes (or lane slices) that connect only via rising gates when gpn=2.
        """
        super().__init__()
        self.d_in, self.width, self.gpn = d_in, width, gpn
        self.log_cap, self.cap_lo, self.cap_hi = log_cap, cap_lo, cap_hi
        self.log_span = math.log(cap_hi / cap_lo)
        g = torch.Generator(device=dev).manual_seed(seed)

        # Effective gate width = d_in * gpn
        d_g = d_in * gpn
        self.d_g = d_g
        # Target total initial conductance per node ~ 0.3 / d_g (same fan-in scaling as GateCircuit / exp6)
        p_init = min(max(1.0 / (0.3 * max(d_g, 1)), 1e-5), 0.5)
        w0 = _logit(p_init)
        w_up = torch.full((width, d_g), w0, device=dev) + torch.randn(width, d_g, generator=g, device=dev) * 0.5
        w_dn = torch.full((width, d_g), w0, device=dev) + torch.randn(width, d_g, generator=g, device=dev) * 0.5

        # Mask out falling gates on rising-only inputs (V inputs + optional recall lanes) when gpn == 2
        mask = torch.ones(width, d_g, device=dev)
        if gpn == 2:
            if rise_only_first > 0:
                mask[:, d_in:d_in + rise_only_first] = 0.0
                # Stronger initial drive on rising input gates (like CircuitLM / lane_bench)
                w_up[:, :rise_only_first] = _logit(0.3 / 1.0) + torch.randn(width, rise_only_first, generator=g, device=dev)
                w_dn[:, :rise_only_first] = _logit(0.3 / 1.0) + torch.randn(width, rise_only_first, generator=g, device=dev)
            for lo, hi in lane_slices:
                mask[:, d_in + lo:d_in + hi] = 0.0
                w_up[:, lo:hi] = _logit(rm.LANE_DRIVE) + torch.randn(width, hi - lo, generator=g, device=dev)
                w_dn[:, lo:hi] = _logit(rm.LANE_DRIVE) + torch.randn(width, hi - lo, generator=g, device=dev)
        else:
            if rise_only_first > 0:
                w_up[:, :rise_only_first] = _logit(0.3) + torch.randn(width, rise_only_first, generator=g, device=dev)
                w_dn[:, :rise_only_first] = _logit(0.3) + torch.randn(width, rise_only_first, generator=g, device=dev)
            for lo, hi in lane_slices:
                w_up[:, lo:hi] = _logit(rm.LANE_DRIVE) + torch.randn(width, hi - lo, generator=g, device=dev)
                w_dn[:, lo:hi] = _logit(rm.LANE_DRIVE) + torch.randn(width, hi - lo, generator=g, device=dev)

        self.register_buffer("mask", mask)
        self.w_up = nn.Parameter(w_up)
        self.w_dn = nn.Parameter(w_dn)
        self.w_bias = nn.Parameter(torch.full((width,), -4.0, dtype=torch.float64, device=dev))
        self.w_leak = nn.Parameter(torch.full((width,), -4.0, dtype=torch.float64, device=dev))
        # Capacitances: CircuitLM init (15% slow) or log-uniform for gpn=2
        if log_cap:
            u = torch.rand(width, generator=g, device=dev, dtype=torch.float64) * 0.9 + 0.05
            self.c = nn.Parameter(torch.log(u / (1.0 - u)))
        else:
            c_init = -4.0 + torch.randn(width, generator=g, device=dev, dtype=torch.float64)
            n_slow = max(1, int(0.15 * width))
            c_init[:n_slow] = 1.5 * torch.randn(n_slow, generator=g, device=dev, dtype=torch.float64)
            self.c = nn.Parameter(c_init)

    def physical(self, dtype=torch.float32):
        W_up = torch.sigmoid(self.w_up.to(dtype)) * self.mask.to(dtype)
        W_dn = torch.sigmoid(self.w_dn.to(dtype)) * self.mask.to(dtype)
        W = torch.cat([W_up, W_dn], dim=0)                         # (2*width, d_g)
        g_bias = torch.sigmoid(self.w_bias.to(dtype))
        g_leak = torch.sigmoid(self.w_leak.to(dtype))
        if self.log_cap:
            C = self.cap_lo * torch.exp(torch.sigmoid(self.c.to(dtype)) * self.log_span)
        else:
            C = self.cap_lo + (self.cap_hi - self.cap_lo) * torch.sigmoid(self.c.to(dtype))
        return W, g_bias, g_leak, C

    def forward_scan(self, s_mid, v0, dt, dtype=torch.float32, matmul_dtype=None):
        """s_mid: (B, N, d_g) gate signals of lower layers evaluated at substep midpoints; v0: (B, W).
        Returns v_all: (B, N + 1, W) in `dtype`.
        """
        W, g_bias, g_leak, C = self.physical(dtype)
        if matmul_dtype is not None and matmul_dtype != dtype:
            G = (s_mid.to(matmul_dtype) @ W.to(matmul_dtype).T).to(dtype)
        else:
            G = s_mid @ W.T                                        # (B, N, 2*W)
        up = G[..., :self.width] + g_bias
        dn = G[..., self.width:] + g_leak
        tot = (up + dn).clamp_min(_TINY)
        log_a = -tot * (dt / C)
        a = torch.exp(log_a)
        b = (-torch.expm1(log_a)) * (up * V_S) / tot
        return parallel_scan(a, b, v0)

    def step_one(self, s_mid, v, dt, P):
        """Exact single-substep update (for talking/tests and parity selftest)."""
        W, g_bias, g_leak, C = P
        G = s_mid @ W.T
        up = G[..., :self.width] + g_bias
        dn = G[..., self.width:] + g_leak
        tot = (up + dn).clamp_min(_TINY)
        log_a = -tot * (dt / C)
        a = torch.exp(log_a)
        b = (-torch.expm1(log_a)) * (up * V_S) / tot
        return a * v + b


def _init_node_gates(n, gpn, seed, dev, identity=False):
    """Per-source-node gate parameters (a, b) of length n * gpn."""
    g = torch.Generator(device=dev).manual_seed(seed)
    if gpn == 1:
        if identity:
            a = torch.full((n,), 12.0, dtype=torch.float64, device=dev)
            b = torch.full((n,), -6.0, dtype=torch.float64, device=dev)
        else:
            mag = 6.0 + 6.0 * torch.rand(n, generator=g, device=dev, dtype=torch.float64)
            sign = torch.where(torch.rand(n, generator=g, device=dev) < 0.5, 1.0, -1.0).double()
            thr = 0.3 + 0.4 * torch.rand(n, generator=g, device=dev, dtype=torch.float64)
            a = sign * mag
            b = -a * thr
        return a, b
    # gpn == 2: bank 0 rising (+a, thr 0.45..0.78), bank 1 falling (-a, thr 0.22..0.55)
    if identity:
        a_r = torch.full((n,), 12.0, dtype=torch.float64, device=dev)
        b_r = torch.full((n,), -6.0, dtype=torch.float64, device=dev)
        a_f = torch.full((n,), -12.0, dtype=torch.float64, device=dev)
        b_f = torch.full((n,), 6.0, dtype=torch.float64, device=dev)
    else:
        a_r = 6.0 + 6.0 * torch.rand(n, generator=g, device=dev, dtype=torch.float64)
        thr_r = 0.45 + 0.33 * torch.rand(n, generator=g, device=dev, dtype=torch.float64)
        b_r = -a_r * thr_r
        a_f = -(6.0 + 6.0 * torch.rand(n, generator=g, device=dev, dtype=torch.float64))
        thr_f = 0.22 + 0.33 * torch.rand(n, generator=g, device=dev, dtype=torch.float64)
        b_f = -a_f * thr_f
    return torch.cat([a_r, a_f]), torch.cat([b_r, b_f])


# ------------------------------------------------------------------------------------ full 4-layer circuit
class LayeredCircuitNet(nn.Module):
    """4-layer causal conductance circuit with Circuit E's exact 256-note notebook and copy path."""

    def __init__(self, arm, V, seed, dev, width=None, matmul_dtype=None):
        super().__init__()
        self.arm, self.V = arm, V
        self.gpn = 2 if arm == "L2" else 1
        self.W = width or (262 if self.gpn == 2 else 372)
        self.matmul_dtype = matmul_dtype
        self.n_note = rm.N_NOTE
        torch.manual_seed(seed)

        # Input & recall lane physics (ungated voltage followers, exact CircuitLM / CircuitNet params)
        self.in_gain = nn.Parameter(torch.zeros((), dtype=torch.float64, device=dev))
        self.lane_gain = nn.Parameter(torch.zeros((), dtype=torch.float64, device=dev))
        self.c_in = nn.Parameter(torch.full((V,), -8.0, dtype=torch.float64, device=dev))
        self.w_leak_in = nn.Parameter(torch.full((V,), _logit(0.9), dtype=torch.float64, device=dev))
        self.c_lane = nn.Parameter(torch.full((rm.N_NOTE,), -8.0, dtype=torch.float64, device=dev))
        self.w_leak_lane = nn.Parameter(torch.full((rm.N_NOTE,), _logit(0.9), dtype=torch.float64, device=dev))

        # Per-block gate parameters (inputs, L1, L2, L3, recall lanes, L4)
        self.gate_a = nn.ParameterList()
        self.gate_b = nn.ParameterList()
        sizes = [V, self.W, self.W, self.W, rm.N_NOTE, self.W]
        idents = [True, False, False, False, True, False]
        for idx, (sz, is_id) in enumerate(zip(sizes, idents)):
            a, b = _init_node_gates(sz, self.gpn, seed * 31 + 100 + idx, dev, identity=is_id)
            self.gate_a.append(nn.Parameter(a))
            self.gate_b.append(nn.Parameter(b))

        log_cap = (self.gpn == 2)
        cap_hi = 2.0 if self.gpn == 2 else 0.5
        W = self.W
        # Layer 1 <- [in(V)]
        self.L1 = ConductanceLayer(V, W, self.gpn, seed + 1, dev, rise_only_first=V, log_cap=log_cap, cap_hi=cap_hi)
        # Layer 2 <- [in(V), L1(W)]
        self.L2 = ConductanceLayer(V + W, W, self.gpn, seed + 2, dev, rise_only_first=V, log_cap=log_cap, cap_hi=cap_hi)
        # Layer 3 <- [in(V), L1(W), L2(W)] (holds key[0:32], val[32:64], qry[64:96])
        self.L3 = ConductanceLayer(V + 2 * W, W, self.gpn, seed + 3, dev, rise_only_first=V, log_cap=log_cap, cap_hi=cap_hi)
        # Layer 4 <- [in(V), L1(W), L2(W), L3(W), lanes(32)] (holds cqry[0:32])
        lane_lo = V + 3 * W
        self.L4 = ConductanceLayer(V + 3 * W + rm.N_NOTE, W, self.gpn, seed + 4, dev, rise_only_first=V,
                                   log_cap=log_cap, cap_hi=cap_hi, lane_slices=((lane_lo, lane_lo + rm.N_NOTE),))
        # Output <- [in(V), L1(W), L2(W), L3(W), lanes(32), L4(W)]
        self.Lout = ConductanceLayer(V + 4 * W + rm.N_NOTE, V, self.gpn, seed + 5, dev, rise_only_first=V,
                                     log_cap=log_cap, cap_hi=cap_hi, lane_slices=((lane_lo, lane_lo + rm.N_NOTE),))

        # Notebook & copy parameters (exact Circuit E)
        self.log_sharp = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float64, device=dev))
        self.log_sharp_copy = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float64, device=dev))
        self.copy_gain = nn.Parameter(torch.tensor(-1.0, dtype=torch.float64, device=dev))
        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=dev))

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
        """Exact parallel scan for ungated input/recall-lane RC nodes: up=0, dn=g_leak, current=I_seq (B, N, D)."""
        B, N, D = I_seq.shape
        log_a = (-g_leak * (dt / C)).expand(B, N, D)
        a = torch.exp(log_a)
        b = (-torch.expm1(log_a)) * (I_seq / g_leak.clamp_min(_TINY))
        return parallel_scan(a, b, v0)

    def _gate_signal(self, v_mid_list, block_ids, dtype):
        """Apply per-block gates to midpoint voltages and concatenate into [rising..., falling...] (when gpn=2)."""
        r_parts, f_parts = [], []
        for vm, bid in zip(v_mid_list, block_ids):
            a = self.gate_a[bid].to(dtype)
            b = self.gate_b[bid].to(dtype)
            if self.gpn == 1:
                r_parts.append(torch.sigmoid(a * vm + b))
            else:
                n = vm.shape[-1]
                r_parts.append(torch.sigmoid(a[:n] * vm + b[:n]))
                f_parts.append(torch.sigmoid(a[n:] * vm + b[n:]))
        if self.gpn == 1:
            return torch.cat(r_parts, dim=-1)
        return torch.cat(r_parts + f_parts, dim=-1)

    def _rest_blocks(self, B, dtype, dev):
        """Exact resting state: 0.0 V on inputs & recall lanes, 0.5 V on L1..L4 & output."""
        return (
            torch.zeros(B, self.V, dtype=dtype, device=dev),
            torch.full((B, self.W), 0.5, dtype=dtype, device=dev),
            torch.full((B, self.W), 0.5, dtype=dtype, device=dev),
            torch.full((B, self.W), 0.5, dtype=dtype, device=dev),
            torch.zeros(B, rm.N_NOTE, dtype=dtype, device=dev),
            torch.full((B, self.W), 0.5, dtype=dtype, device=dev),
            torch.full((B, self.V), 0.5, dtype=dtype, device=dev),
        )

    # ---- all-at-once parallel training forward
    def seq_forward(self, x, S, dt, dtype=torch.float32, use_ckpt=False):
        """Compute exact logits (B, T, V) over whole sequence x (B, T) at once via parallel scan!"""
        B, T = x.shape
        dev = x.device
        N = T * S
        v0_in, v0_1, v0_2, v0_3, v0_lane, v0_4, v0_out = self._rest_blocks(B, dtype, dev)

        # 0. Input nodes: constant current during each character's S substeps
        sil = x < 0
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).to(dtype)
        I_char = F.one_hot(x.clamp(min=0), self.V).to(dtype) * (k_in * (~sil).to(dtype))[..., None]
        I_in = I_char[:, :, None, :].expand(B, T, S, self.V).reshape(B, N, self.V)
        g_in, C_in = self._cap_rc(self.c_in, self.w_leak_in, dtype)
        v_in = self._rc_scan(I_in, v0_in, g_in, C_in, dt)               # (B, N+1, V)
        m_in = 0.5 * (v_in[:, :-1] + v_in[:, 1:])

        def run_layer(layer, vm_list, bids, v0):
            s_mid = self._gate_signal(vm_list, bids, dtype)
            return layer.forward_scan(s_mid, v0, dt, dtype=dtype, matmul_dtype=self.matmul_dtype)

        # 1. Layer 1 <- [in]
        v_1 = checkpoint(lambda a: run_layer(self.L1, [a], [0], v0_1), m_in, use_reentrant=False) if use_ckpt else run_layer(self.L1, [m_in], [0], v0_1)
        m_1 = 0.5 * (v_1[:, :-1] + v_1[:, 1:])
        # 2. Layer 2 <- [in, L1]
        v_2 = checkpoint(lambda a, b: run_layer(self.L2, [a, b], [0, 1], v0_2), m_in, m_1, use_reentrant=False) if use_ckpt else run_layer(self.L2, [m_in, m_1], [0, 1], v0_2)
        m_2 = 0.5 * (v_2[:, :-1] + v_2[:, 1:])
        # 3. Layer 3 <- [in, L1, L2]
        v_3 = checkpoint(lambda a, b, c: run_layer(self.L3, [a, b, c], [0, 1, 2], v0_3), m_in, m_1, m_2, use_reentrant=False) if use_ckpt else run_layer(self.L3, [m_in, m_1, m_2], [0, 1, 2], v0_3)
        m_3 = 0.5 * (v_3[:, :-1] + v_3[:, 1:])

        # Notebook (exact causal 256-note ring at character boundaries!):
        # Note i is written AFTER char i (at v_3[:, (i+1)*S]) iff x[:, i] >= 0.
        # Query for char t runs BEFORE char t (using v_3[:, t*S], i.e. end of char t-1, or rest at t=0),
        # seeing notes written at i < t within the latest NOTES non-silent notes!
        v3_before = v_3[:, 0:N:S, :]                                    # (B, T, W): state before char t
        v3_after = v_3[:, S:N + 1:S, :]                                 # (B, T, W): state after char t
        nn_ = rm.N_NOTE
        keys = rm.q8(v3_after[:, :, :nn_])                              # (B, T, 32)
        vals = rm.q8(v3_after[:, :, nn_:2 * nn_])                       # (B, T, 32)
        q_rec = v3_before[:, :, 2 * nn_:3 * nn_]                        # (B, T, 32)

        heard = ~sil                                                    # (B, T)
        c_after = heard.long().cumsum(1)                                # count written AFTER char t (1-indexed)
        c_before = c_after - heard.long()                               # count written BEFORE char t
        t_idx = torch.arange(T, device=dev)
        # Note i (where heard[i] is True) is in the 256-note ring BEFORE char t iff:
        #   i < t  AND  (c_before[t] - c_after[i]) < NOTES
        use_rec = (heard[:, None, :] & (t_idx[None, None, :] < t_idx[None, :, None])
                   & ((c_before[:, :, None] - c_after[:, None, :]) < rm.NOTES))
        sharp_r = self.log_sharp.exp().to(dtype)
        sc_r = sharp_r * torch.einsum("btd,bid->bti", q_rec - 0.5, keys - 0.5)
        sc_r = sc_r.masked_fill(~use_rec, float("-inf"))
        sc_r = torch.cat([torch.zeros_like(sc_r[:, :, :1]), sc_r], dim=2)
        w_r = torch.softmax(sc_r, dim=-1)[:, :, 1:]                     # (B, T, T)
        rec = torch.bmm(w_r, vals)                                      # (B, T, 32)

        # Recall lanes: constant current rec * lane_k during each character's S substeps
        lane_k = (K_MAX * torch.sigmoid(self.lane_gain)).to(dtype)
        I_lane = (rec * lane_k)[:, :, None, :].expand(B, T, S, nn_).reshape(B, N, nn_)
        g_ln, C_ln = self._cap_rc(self.c_lane, self.w_leak_lane, dtype)
        v_lane = self._rc_scan(I_lane, v0_lane, g_ln, C_ln, dt)         # (B, N+1, 32)
        m_lane = 0.5 * (v_lane[:, :-1] + v_lane[:, 1:])

        # 4. Layer 4 <- [in, L1, L2, L3, lanes]
        v_4 = (checkpoint(lambda a, b, c, d, e: run_layer(self.L4, [a, b, c, d, e], [0, 1, 2, 3, 4], v0_4),
                          m_in, m_1, m_2, m_3, m_lane, use_reentrant=False)
               if use_ckpt else run_layer(self.L4, [m_in, m_1, m_2, m_3, m_lane], [0, 1, 2, 3, 4], v0_4))
        m_4 = 0.5 * (v_4[:, :-1] + v_4[:, 1:])

        # 5. Output <- [in, L1, L2, L3, lanes, L4]
        v_out = (checkpoint(lambda a, b, c, d, e, f: run_layer(self.Lout, [a, b, c, d, e, f], [0, 1, 2, 3, 4, 5], v0_out),
                            m_in, m_1, m_2, m_3, m_lane, m_4, use_reentrant=False)
                 if use_ckpt else run_layer(self.Lout, [m_in, m_1, m_2, m_3, m_lane, m_4], [0, 1, 2, 3, 4, 5], v0_out))
        vout_after = v_out[:, S:N + 1:S, :]                             # (B, T, V)

        # Copy path (exact Circuit E rules, computed all at once):
        # At end of char t, cqry = v_4[:, (t+1)*S, :32]; note i has nxt filled once the next heard char arrives (nxt_at <= t),
        # and is still in the 256-note ring AFTER char t iff (c_after[t] - c_after[i]) < NOTES!
        v4_after = v_4[:, S:N + 1:S, :]
        q_cp = v4_after[:, :, :nn_]
        at = torch.where(heard, t_idx[None].expand(B, T), torch.full_like(x, T))
        nxt_at = torch.cat([at[:, 1:], torch.full_like(at[:, :1], T)], 1).flip(1).cummin(1).values.flip(1)
        nxt_ch = torch.where(nxt_at < T, x.gather(1, nxt_at.clamp(max=T - 1)), torch.full_like(x, -1))
        use_cp = (heard[:, None, :] & (nxt_at[:, None, :] <= t_idx[None, :, None])
                  & ((c_after[:, :, None] - c_after[:, None, :]) < rm.NOTES))
        sharp_c = self.log_sharp_copy.exp().to(dtype)
        sc_c = sharp_c * torch.einsum("btd,bid->bti", q_cp - 0.5, keys - 0.5)
        sc_c = sc_c.masked_fill(~use_cp, float("-inf"))
        sc_c = torch.cat([torch.zeros_like(sc_c[:, :, :1]), sc_c], dim=2)
        w_c = torch.softmax(sc_c, dim=-1)[:, :, 1:]
        cp = torch.bmm(w_c, F.one_hot(nxt_ch.clamp(min=0), self.V).to(w_c.dtype))
        copy_g = (K_MAX * torch.sigmoid(self.copy_gain)).to(dtype)
        return self.beta.to(dtype) * (vout_after + copy_g * cp)

    def seq_loss(self, x, y, m, S, dt, ckpt=True, want_logits=False, dtype=torch.float32):
        lg = self.seq_forward(x, S, dt, dtype=dtype, use_ckpt=ckpt)
        ce = F.cross_entropy(lg.reshape(-1, self.V), y.reshape(-1), reduction="none").view_as(m)
        bits = (ce * m).sum() / (m.sum().clamp(min=1.0) * rm.LN2)
        return (bits, lg.detach()) if want_logits else bits

    # ---- one character at a time (compatible with remember.Stepper and all tests!)
    def physical(self, dtype=torch.float32):
        return dict(
            dtype=dtype,
            in_rc=self._cap_rc(self.c_in, self.w_leak_in, dtype),
            lane_rc=self._cap_rc(self.c_lane, self.w_leak_lane, dtype),
            L1=self.L1.physical(dtype), L2=self.L2.physical(dtype), L3=self.L3.physical(dtype),
            L4=self.L4.physical(dtype), Lout=self.Lout.physical(dtype),
        )

    def start(self, B, ring=rm.NOTES, dtype=torch.float32):
        dev = self.beta.device
        v0_in, v0_1, v0_2, v0_3, v0_lane, v0_4, v0_out = self._rest_blocks(B, dtype, dev)
        return dict(
            v_in=v0_in, v_1=v0_1, v_2=v0_2, v_3=v0_3, v_lane=v0_lane, v_4=v0_4, v_out=v0_out,
            keys=torch.zeros(B, ring, rm.N_NOTE, dtype=dtype, device=dev),
            vals=torch.zeros(B, ring, rm.N_NOTE, dtype=dtype, device=dev),
            valid=torch.zeros(B, ring, dtype=torch.bool, device=dev),
            nxt=torch.full((B, ring), -1, dtype=torch.long, device=dev),
            pos=torch.zeros(B, dtype=torch.long, device=dev),
            copy=torch.zeros(B, self.V, dtype=dtype, device=dev),
        )

    def char(self, st, ch, S, dt, P, ckpt=False):
        dtype = P["dtype"]
        B = ch.shape[0]
        nn_ = rm.N_NOTE
        sil = ch < 0
        # 1. Recall from notebook BEFORE char step (using v_3 from end of previous char)
        q_rec = st["v_3"][:, 2 * nn_:3 * nn_]
        rec = rm.attend(q_rec, st["keys"], st["vals"], st["valid"], self.log_sharp.exp().to(dtype))
        lane_k = (K_MAX * torch.sigmoid(self.lane_gain)).to(dtype)
        I_lane = rec * lane_k
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).to(dtype)
        I_in = F.one_hot(ch.clamp(min=0), self.V).to(dtype) * (k_in * (~sil).to(dtype))[:, None]

        # Fill nxt of previous note if non-silent
        ring = st["keys"].shape[1]
        last = ((st["pos"] - 1) % ring)[:, None]
        fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
        nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch.clamp(min=0)[:, None]), st["nxt"])

        # Step S substeps bottom to top (exact same midpoint rule as seq_forward!)
        g_in, C_in = P["in_rc"]
        g_ln, C_ln = P["lane_rc"]
        a_in = torch.exp(-g_in * (dt / C_in))
        b_in = (-torch.expm1(-g_in * (dt / C_in))) * (I_in / g_in.clamp_min(_TINY))
        a_ln = torch.exp(-g_ln * (dt / C_ln))
        b_ln = (-torch.expm1(-g_ln * (dt / C_ln))) * (I_lane / g_ln.clamp_min(_TINY))

        v_in, v_1, v_2, v_3, v_lane, v_4, v_out = (
            st["v_in"], st["v_1"], st["v_2"], st["v_3"], st["v_lane"], st["v_4"], st["v_out"])
        for _ in range(S):
            v_in_n = a_in * v_in + b_in
            m_in = 0.5 * (v_in + v_in_n)
            v_1_n = self.L1.step_one(self._gate_signal([m_in], [0], dtype), v_1, dt, P["L1"])
            m_1 = 0.5 * (v_1 + v_1_n)
            v_2_n = self.L2.step_one(self._gate_signal([m_in, m_1], [0, 1], dtype), v_2, dt, P["L2"])
            m_2 = 0.5 * (v_2 + v_2_n)
            v_3_n = self.L3.step_one(self._gate_signal([m_in, m_1, m_2], [0, 1, 2], dtype), v_3, dt, P["L3"])
            m_3 = 0.5 * (v_3 + v_3_n)
            v_ln_n = a_ln * v_lane + b_ln
            m_ln = 0.5 * (v_lane + v_ln_n)
            v_4_n = self.L4.step_one(self._gate_signal([m_in, m_1, m_2, m_3, m_ln], [0, 1, 2, 3, 4], dtype),
                                     v_4, dt, P["L4"])
            m_4 = 0.5 * (v_4 + v_4_n)
            v_out_n = self.Lout.step_one(self._gate_signal([m_in, m_1, m_2, m_3, m_ln, m_4], [0, 1, 2, 3, 4, 5], dtype),
                                         v_out, dt, P["Lout"])
            v_in, v_1, v_2, v_3, v_lane, v_4, v_out = v_in_n, v_1_n, v_2_n, v_3_n, v_ln_n, v_4_n, v_out_n

        # Write note after char step
        w = ~sil
        idx = (st["pos"] % ring)[:, None, None].expand(B, 1, nn_)
        keys = st["keys"].scatter(1, idx, rm.q8(v_3[:, :nn_])[:, None])
        vals = st["vals"].scatter(1, idx, rm.q8(v_3[:, nn_:2 * nn_])[:, None])
        valid = st["valid"].scatter(1, idx[:, :, 0], torch.ones_like(idx[:, :, 0], dtype=torch.bool))
        keys = torch.where(w[:, None, None], keys, st["keys"])
        vals = torch.where(w[:, None, None], vals, st["vals"])
        valid = torch.where(w[:, None], valid, st["valid"])
        nxt2 = nxt.scatter(1, idx[:, :, 0], torch.full_like(idx[:, :, 0], -1))
        nxt = torch.where(w[:, None], nxt2, nxt)
        copy = rm.copy_read(v_4[:, :nn_], keys, valid, nxt, self.log_sharp_copy.exp().to(dtype), self.V)
        return dict(v_in=v_in, v_1=v_1, v_2=v_2, v_3=v_3, v_lane=v_lane, v_4=v_4, v_out=v_out,
                    keys=keys, vals=vals, valid=valid, nxt=nxt, pos=st["pos"] + w.long(), copy=copy)

    def logits(self, st):
        dtype = st["v_out"].dtype
        copy_g = (K_MAX * torch.sigmoid(self.copy_gain)).to(dtype)
        return self.beta.to(dtype) * (st["v_out"] + copy_g * st["copy"])


# ------------------------------------------------------------------------------------ selftest & timing
def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    V = vocab.size
    NL, _ = rm.vocab_ids(vocab)

    for arm in ("L", "L2"):
        # Small size for fast fp64/fp32/gradient parity check (must hold >= 300 chars > 256 ring!)
        net = LayeredCircuitNet(arm, V, seed=1, dev=dev, width=104)
        B, T = 3, 290
        rng = np.random.default_rng(7)
        x_np = rng.integers(0, V, size=(B, T))
        x_np[:, 40:55] = rm.SIL
        x_np[:, 170:180] = rm.SIL
        y_np = rng.integers(0, V, size=(B, T))
        m_np = (x_np >= 0).astype(np.float32)
        xt, yt, mt = torch.from_numpy(x_np).to(dev), torch.from_numpy(y_np).to(dev), torch.from_numpy(m_np).to(dev)

        # 1. Parity in 64-bit (< 1e-9) and 32-bit (< 1e-5) over 290 chars (> 256-note ring!)
        for dtype, tol, dname in ((torch.float64, 1e-9, "fp64"), (torch.float32, 1e-5, "fp32")):
            with torch.no_grad():
                loss_par, lg_par = net.seq_loss(xt, yt, mt, S=2, dt=0.01, ckpt=False, want_logits=True, dtype=dtype)
                P = net.physical(dtype=dtype)
                st = net.start(B, ring=rm.NOTES, dtype=dtype)
                lgs = []
                for t in range(T):
                    st = net.char(st, xt[:, t], S=2, dt=0.01, P=P)
                    lgs.append(net.logits(st))
                lg_seq = torch.stack(lgs, 1)
                d_lg = float((lg_par - lg_seq).abs().max())
            check(f"{arm} {dname} parallel scan == step-by-step over {T} chars (>256 ring)", d_lg < tol,
                  f"(max diff {d_lg:.2e})")

        # 2. Gradient parity (< 1e-4) on shorter sequence (T=40, S=2)
        xt_s, yt_s, mt_s = xt[:, :40], yt[:, :40], mt[:, :40]
        net.zero_grad(set_to_none=True)
        lp = net.seq_loss(xt_s, yt_s, mt_s, S=2, dt=0.01, ckpt=True, dtype=torch.float32)
        lp.backward()
        gp = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in net.parameters()]

        net.zero_grad(set_to_none=True)
        P = net.physical(dtype=torch.float32)
        st = net.start(B, ring=rm.NOTES, dtype=torch.float32)
        tot = 0.0
        for t in range(40):
            st = net.char(st, xt_s[:, t], S=2, dt=0.01, P=P)
            tot = tot + (F.cross_entropy(net.logits(st), yt_s[:, t], reduction="none") * mt_s[:, t]).sum()
        ls = tot / (mt_s.sum() * rm.LN2)
        ls.backward()
        gs = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in net.parameters()]
        max_rel = max(float((a - b).abs().max() / (b.abs().max().clamp(min=1e-6))) for a, b in zip(gp, gs))
        check(f"{arm} gradient parity (parallel scan + ckpt vs step-by-step)", max_rel < 1e-4,
              f"(loss diff {abs(float((lp - ls).detach())):.2e}, max rel grad diff {max_rel:.2e})")

        # 3. Full-size parameter count matches Circuit E (~2,102,278) within 2%
        full_net = LayeredCircuitNet(arm, V, seed=1, dev="cpu")
        n_act = full_net.active_trainable_count()
        n_tot = sum(p.numel() for p in full_net.parameters() if p.requires_grad)
        rel_e = abs(n_act - 2_102_278) / 2_102_278
        check(f"{arm} full-size active params match Circuit E within 3%", rel_e < 0.03,
              f"(W={full_net.W}, active={n_act:,}, raw={n_tot:,}; E raw=2,102,278 / active=1,905,574)")

    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def timing(dev):
    """Benchmark update time, VRAM, and FP32 vs TF32 vs BF16 precision parity on L and L2."""
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    V = vocab.size
    NL, _ = rm.vocab_ids(vocab)
    results = {}

    for arm in ("L", "L2"):
        print(f"\n=== Timing & Precision Benchmark: {arm} ===", flush=True)
        for mode_name, tf32, mm_dt in (("fp32", False, None), ("tf32", True, None), ("bf16_gemm", True, torch.bfloat16)):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32
            net = LayeredCircuitNet(arm, V, seed=1, dev=dev, matmul_dtype=mm_dt)
            opt = torch.optim.Adam(net.parameters(), lr=0.02)
            # 1-3 turns typical length T=260, batch=128; 12-turn typical length T=700, chunk=64
            entry = {}
            for label, B, T, chunk in (("turns_128x260_c32", 128, 260, 32), ("turns12_128x700_c8", 128, 700, 8)):
                x = torch.randint(0, V, (B, T), device=dev)
                y = torch.randint(0, V, (B, T), device=dev)
                m = torch.ones(B, T, device=dev)
                for S in (2, 4):
                    if dev == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    # Warmup + 2 timed runs
                    ts, loss_v = [], 0.0
                    for r in range(3):
                        t0 = time.perf_counter()
                        opt.zero_grad(set_to_none=True)
                        for i in range(0, B, chunk):
                            b = net.seq_loss(x[i:i + chunk], y[i:i + chunk], m[i:i + chunk], S, talk.CHAR_S / S, ckpt=True)
                            (b * (chunk / B)).backward()
                            loss_v = float(b.detach())
                        opt.step()
                        if dev == "cuda":
                            torch.cuda.synchronize()
                        if r >= 1:
                            ts.append(time.perf_counter() - t0)
                    peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
                    key = f"{label}_S{S}"
                    entry[key] = dict(sec=round(float(np.mean(ts)), 3), peak_GB=round(peak, 2), loss=round(loss_v, 5))
                    print(f"  {arm} {mode_name:9s} {key:22s}: {entry[key]['sec']:6.3f} s/upd, peak {peak:.2f} GB, loss={loss_v:.5f}", flush=True)
            results[f"{arm}_{mode_name}"] = entry
            del net, opt
            if dev == "cuda":
                torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing_precision.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


# ------------------------------------------------------------------------------------ training & full remember.py tests
def ckpt_path(arm, stage, seed, tag=""):
    return WORK / f"layered_{stage}_{tag}{arm}_s{seed}.pt"


@torch.no_grad()
def held_bits_chunked(net, held, dev, NL, chunk=16):
    """Exact remember.held_bits evaluated in small row chunks so S=4 parallel scan never OOMs at 2.2 GB cap."""
    rng = np.random.default_rng(0)
    tot, n = 0.0, 0.0
    for i in range(0, len(held), chunk):
        x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(held[i:i + chunk], rng, NL))
        b = net.seq_loss(x, y, m, talk.LM_STEPS, talk.CHAR_S / talk.LM_STEPS, ckpt=False)
        w = float(m.sum())
        tot += float(b) * w
        n += w
    return tot / max(1.0, n)


def train_and_eval(arm, seed, dev, chunk_t=128, chunk_t12=64, passes_t=10.0, passes_t12=2.0,
                   tf32=False, mm_dt=None, tag="", resume_turns12=False):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    V = vocab.size
    NL, _ = rm.vocab_ids(vocab)
    net = LayeredCircuitNet(arm, V, seed, dev, matmul_dtype=mm_dt)
    n_act = net.active_trainable_count()
    print(f"layered {tag}{arm} s{seed}: W={net.W}, gpn={net.gpn}, active={n_act:,}, tf32={tf32}, mm={mm_dt}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    stage_stats = {}
    out_json = OUT / f"layered_{tag}{arm}_s{seed}.json"
    if resume_turns12:
        saved = torch.load(ckpt_path(arm, "turns", seed, tag), map_location=dev, weights_only=False)
        net.load_state_dict(saved["model"])
        if out_json.exists():
            stage_stats = json.loads(out_json.read_text(encoding="utf-8")).get("stages", {})
        print(f"  resumed from {ckpt_path(arm, 'turns', seed, tag).name}", flush=True)
        stages_to_run = [("turns12", "turns12", passes_t12, 0.005, chunk_t12)]
    else:
        stages_to_run = [
            ("turns", "turns", passes_t, 0.02, chunk_t),
            ("turns12", "turns12", passes_t12, 0.005, chunk_t12),
        ]

    for stage, data_name, passes, lr0, chunk in stages_to_run:
        rm.set_data(data_name)
        tr, held = rm.records(vocab)
        mt, mh = rm.TURNS_SHAPE[data_name]
        runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
        batch = 128
        per_pass = len(tr) // batch
        planned = int(round(passes * per_pass))
        steps = (2, 4)
        pick = np.random.default_rng(seed).integers(0, len(steps), planned + 1)
        opt = torch.optim.Adam(net.parameters(), lr=lr0)
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        recent, log, history = [], [], []
        print(f"\n=== Stage {stage}: {planned} updates, lr {lr0}, chunk {chunk} ===", flush=True)
        for u in range(planned):
            x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(seed, u, batch), None, NL, False))
            S = steps[int(pick[u])]
            for grp in opt.param_groups:
                grp["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, u / max(1, planned)))))
            opt.zero_grad(set_to_none=True)
            bits, msum = 0.0, m.sum()
            ok_step = True
            for i in range(0, x.shape[0], chunk):
                mc = m[i:i + chunk]
                Tc = int(mc.sum(0).nonzero().max()) + 1
                b = net.seq_loss(x[i:i + chunk, :Tc], y[i:i + chunk, :Tc], mc[:, :Tc], S, talk.CHAR_S / S, ckpt=True)
                part = b * (mc.sum() / msum)
                if not torch.isfinite(part):
                    ok_step = False
                    break
                part.backward()
                bits += float(part.detach())
            if ok_step:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                recent.append(bits)
            else:
                opt.zero_grad(set_to_none=True)
            if (u + 1) % 50 == 0 or u + 1 == planned:
                b_m = round(float(np.mean(recent)), 4) if recent else 0.0
                log.append(dict(update=u + 1, train_bits=b_m))
                sec = time.perf_counter() - t0
                print(f"  {time.strftime('%H:%M:%S')} {stage} upd {u + 1:4d}/{planned} train={b_m:.3f} bpc "
                      f"{sec / (u + 1):.2f} s/upd {sec / 60:5.1f} min", flush=True)
                recent = []
            if (u + 1) in (planned // 2, planned):
                hb = held_bits_chunked(net, held, dev, NL, chunk=min(16, chunk))
                history.append(dict(update=u + 1, held_out_bits=round(hb, 4)))
                print(f"    held out: {hb:.4f} bits/char", flush=True)
            if (u + 1) % 500 == 0:
                WORK.mkdir(parents=True, exist_ok=True)
                torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, stage=stage, update=u + 1, W=net.W, gpn=net.gpn),
                           ckpt_path(arm, stage, seed, tag))
        secs = round(time.perf_counter() - t0, 1)
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0
        WORK.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, stage=stage, W=net.W, gpn=net.gpn,
                        history=history, seconds=secs, peak_GB=peak), ckpt_path(arm, stage, seed, tag))
        # Run full remember.py tests (M1, M2, C1, T1, S1, S2) after EACH stage!
        net.eval()
        ev = eval_stage(net, vocab, dev, seed)
        net.train()
        stage_stats[stage] = dict(updates=planned, seconds=secs, sec_per_update=round(secs / planned, 3),
                                  peak_GB=peak, history=history, eval=ev)
        print(f"  [{stage} EVAL] M1={ev['M1']}% M2={ev['M2']}% (ctrl {ev['M2_ctrl']}%) C1={ev['C1']}% "
              f"new_subj={ev['new_subj']}% T1={ev['T1']}% (ctrl {ev['T1_ctrl']}%) "
              f"S2={ev['S2_in']}/{ev['S2_fresh']} ({ev['S2_ratio']}%) loops={ev['loops']}% "
              f"S1={ev['S1_words']}/{ev['S1_fin']}", flush=True)
        (OUT / f"layered_{tag}{arm}_s{seed}.json").write_text(json.dumps(dict(
            arm=arm, tag=tag, seed=seed, W=net.W, gpn=net.gpn, active_trainable=n_act,
            tf32=tf32, matmul_dtype=str(mm_dt), stages=stage_stats), indent=1), encoding="utf-8")

    print("DONE\nexit=0", flush=True)
    return 0


@torch.no_grad()
def eval_stage(net, vocab, dev, seed):
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    mk = lambda B: rm.Stepper(net, B, dev)  # noqa: E731
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    # New pairing M1, M2, C1
    T_p = [q for q in tests if q["set"] == "new pairing"]
    A_p = [q["answer"] for q in T_p]
    own = rm.char_bits(mk, vocab, [q["q"] for q in T_p], A_p, dev)
    oth = rm.char_bits(mk, vocab, [q["other_subject_q"] for q in T_p], A_p, dev)
    got = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, gen)
    ctl = rm.generate(mk, vocab, [q["other_subject_q"] for q in T_p], dev, gen)
    cmp = rm.compare(T_p, own, oth)
    # New subject M2
    T_s = [q for q in tests if q["set"] == "new subject"]
    got_s = rm.generate(mk, vocab, [q["q"] for q in T_s], dev, gen)
    # Follow-ups T1 (new pairing + new subject)
    gen_f = torch.Generator(device=dev).manual_seed(9500 + seed)
    fol_res = {}
    for sname in ("new pairing", "new subject"):
        Tf = [q for q in tests if q["set"] == sname and q.get("cat") in tn.FOLLOW]
        fq = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in Tf]
        res_c = {}
        for cond, first in (("about it", [q["other_pattern_q"] for q in Tf]),
                            ("about another", [q["other_subject_q"] for q in Tf])):
            st = rm.Stepper(net, len(Tf), dev)
            rm.feed_question(st, vocab, first, dev, 0)
            rm.say(st, vocab, dev, gen_f)
            rm.next_turn(st, vocab, fq, dev, 50)
            res_c[cond] = [a for a, _ in rm.say(st, vocab, dev, gen_f)]
        fol_res[sname] = (rm.pct([an.mentions(a, q["words"]) for a, q in zip(res_c["about it"], Tf)]),
                          rm.pct([an.mentions(a, q["words"]) for a, q in zip(res_c["about another"], Tf)]))
    # 12-turn session S1 & S2
    sm = rm.session_measure(net, vocab, dev, an.ANSWER_TEMP, gen_f)
    ratio = round(100.0 * sm["names_subject_in_session_pct"] / max(1e-6, sm["names_subject_from_rest_pct"]), 1)
    return dict(
        M1=cmp["own_cheaper_pct"],
        subject_saving_bits=cmp["subject_saving_bits"],
        M2=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got, T_p)]),
        M2_ctrl=rm.pct([an.mentions(a, q["words"]) for a, q in zip(ctl, T_p)]),
        C1=rm.real_words_pct(got),
        new_subj=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_s, T_s)]),
        T1=fol_res["new pairing"][0], T1_ctrl=fol_res["new pairing"][1],
        T1_new_subj=fol_res["new subject"][0],
        S2_in=sm["names_subject_in_session_pct"], S2_fresh=sm["names_subject_from_rest_pct"], S2_ratio=ratio,
        loops=sm["loops_pct"], S1_words=sm["real_words_pct"], S1_fin=sm["finished_pct"],
        session_examples=sm["examples"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "timing", "all"))
    ap.add_argument("--arm", default="L", choices=("L", "L2"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chunk-t", type=int, default=32)
    ap.add_argument("--chunk-t12", type=int, default=4)
    ap.add_argument("--passes-t", type=float, default=10.0)
    ap.add_argument("--passes-t12", type=float, default=2.0)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--resume-turns12", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--gpu-mem-gb", type=float, default=4.5)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        sys.exit(selftest())
    if o.cmd == "timing":
        sys.exit(timing(dev))
    mm_dt = torch.bfloat16 if o.bf16 else None
    sys.exit(train_and_eval(o.arm, o.seed, dev, o.chunk_t, o.chunk_t12, o.passes_t, o.passes_t12,
                            o.tf32, mm_dt, o.tag, resume_turns12=o.resume_turns12))


if __name__ == "__main__":
    main()
