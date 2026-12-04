"""Experiment A (exp6): Circuit-Native Core Architecture Shootout on Locked TinyStories.

All candidates are parameter-matched (~7.8M - 8.2M active links) against our
current champion `exp1_parallel_2organ` (2,560 nodes, 7.81M active links, 1.347 bpc,
8-step 1.456, 4->8 delta 0.109) and locked pilot_circuit (2,048 nodes, 8.14M, 1.381 bpc):

  --mode sparse_prior     A1: Parallel 2-organ + DECOUPLED sparse-prior decay (w -> w_off = -8.5)
                              + 3x slower (a, b, c) LR (tests Guardrail 1 without Adam L1 trap!)
  --mode cmos_multigate   A2: Complementary CMOS multi-gate comparators (gates_per_node = 2:
                              each capacitor drives BOTH +a rising & -a falling threshold gates!
                              1,824 nodes x 2 gates = 3,648 gates, ~7.95M active links!)
  --mode highz_3organ     A3: 3-Organ Parallel Cortex with High-Z Sample-and-Hold Memory Organ:
                              Fast (1024, 2-35ms) + Slow (1024, 35-600ms) + High-Z Mem (512, 0.5-5.0s,
                              near-closed leak & sparse write gates -> adaptive tau = C/g_tot!)
  --mode combo            A4: Combines winning mechanisms (CMOS multi-gate + High-Z Memory +
                              optional decoupled sparse prior) for maximum circuit-native capability!

All locked lang/ and model/ files remain 100% untouched.
"""
from __future__ import annotations

import argparse
import collections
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

from lang.chars import Vocab, floor_bits, load_text, n_batches, split_text, stream_batches  # noqa: E402
from model.circuit import G_MAX, K_MAX, V_S  # noqa: E402
from model.gpu_circuit import GateCircuit, Physical, _logit  # noqa: E402

DATA = ROOT.parents[2] / "data"
TEXT_PATH = DATA / "tinystories" / "TinyStories-valid.txt"
_TINY = 1e-30


class CircuitNativeLM(nn.Module):
    """Unified fast exact-ODE circuit supporting multi-gate (gates_per_node>=1), parallel organs,
    High-Z sample-and-hold memory banks, and decoupled sparse-prior decay."""

    def __init__(self, vocab_size: int, mode: str, seed: int = 42, device: str = "cuda",
                 gemm_dtype: torch.dtype = torch.float32,
                 sparse_prior_wd: float = 0.0, w_off: float = -8.5):
        super().__init__()
        self.V = vocab_size
        self.mode = mode
        self.gemm_dtype = gemm_dtype
        self.sparse_prior_wd = float(sparse_prior_wd)
        self.w_off = float(w_off)

        g = torch.Generator(device=device).manual_seed(seed)

        if mode == "sparse_prior":
            # Exact parallel_2organ topology (2,560 nodes, 7.81M active links)
            N, gpn, cap_min, cap_max = 2560, 1, 0.002, 2.0
            mid, bw = 1280, 256
            gate_node = np.arange(N)
            mask = torch.zeros(N, N, device=device, dtype=torch.float32)
            mask[vocab_size:N - vocab_size, :vocab_size] = 1.0
            mask[vocab_size:mid, vocab_size:mid] = 1.0
            mask[mid:N - vocab_size, mid:N - vocab_size] = 1.0
            mask[mid:N - vocab_size, vocab_size:vocab_size + bw] = 1.0
            mask[vocab_size:mid, mid:mid + bw] = 1.0
            mask[N - vocab_size:, :] = 1.0
            self.organ_slices = dict(fast=(vocab_size, mid), slow=(mid, N - vocab_size))

        elif mode == "cmos_multigate":
            # Complementary CMOS multi-gate comparators: 1,824 nodes x 2 gates = 3,648 gates (~7.95M links!)
            N, gpn, cap_min, cap_max = 1824, 2, 0.002, 2.0
            mid, bw = 912, 192
            gate_node = np.tile(np.arange(N), 2)
            D = N * gpn
            mask = torch.zeros(N, D, device=device, dtype=torch.float32)
            # Helper to enable BOTH +a (col c) and -a (col N+c) gates for a column slice
            def allow(r0, r1, c0, c1):
                mask[r0:r1, c0:c1] = 1.0
                mask[r0:r1, N + c0:N + c1] = 1.0

            allow(vocab_size, N - vocab_size, 0, vocab_size)          # inputs -> Fast & Slow
            allow(vocab_size, mid, vocab_size, mid)                   # dense Fast
            allow(mid, N - vocab_size, mid, N - vocab_size)           # dense Slow
            allow(mid, N - vocab_size, vocab_size, vocab_size + bw)   # Fast -> Slow bus
            allow(vocab_size, mid, mid, mid + bw)                     # Slow -> Fast bus
            mask[N - vocab_size:, :] = 1.0                            # Fast & Slow (both gates) -> readout
            self.organ_slices = dict(fast=(vocab_size, mid), slow=(mid, N - vocab_size))

        elif mode == "highz_3organ":
            # 3-Organ Parallel Cortex: Fast (1024) + Slow (1024) + High-Z Sample-and-Hold Memory (512)
            N, gpn, cap_min, cap_max = 2560, 1, 0.002, 5.0
            f_end, s_end = 1024, 2048
            m_start, m_end = 2048, N - vocab_size  # 448 High-Z memory nodes
            bw = 256
            gate_node = np.arange(N)
            mask = torch.zeros(N, N, device=device, dtype=torch.float32)
            # Inputs -> Fast & Slow (and directly readable by Mem write triggers)
            mask[vocab_size:m_end, :vocab_size] = 1.0
            # Dense Fast & Slow
            mask[vocab_size:f_end, vocab_size:f_end] = 1.0
            mask[f_end:s_end, f_end:s_end] = 1.0
            # Fast <-> Slow bidirectional bus
            mask[f_end:s_end, vocab_size:vocab_size + bw] = 1.0
            mask[vocab_size:f_end, f_end:f_end + bw] = 1.0
            # High-Z Memory organ: sparse internal + write buses from Fast & Slow + zero-current broadcast out!
            mask[m_start:m_end, m_start:m_end] = 1.0
            mask[m_start:m_end, vocab_size:vocab_size + bw] = 1.0     # Fast -> Mem write bus
            mask[m_start:m_end, f_end:f_end + bw] = 1.0               # Slow -> Mem write bus
            mask[vocab_size:s_end, m_start:m_end] = 1.0               # Mem -> Fast & Slow zero-current read!
            # Readout sees all 3 parallel organs
            mask[N - vocab_size:, :] = 1.0
            self.organ_slices = dict(fast=(vocab_size, f_end), slow=(f_end, s_end), highz=(m_start, m_end))

        elif mode == "combo":
            # Best-of-all-worlds combo: CMOS multi-gate (2 gates/node) + 3-Organ Parallel (Fast + Slow + High-Z Mem)
            # 1,856 nodes x 2 gates = 3,712 gates (~8.1M active links)
            N, gpn, cap_min, cap_max = 1856, 2, 0.002, 5.0
            f_end, s_end = 768, 1536
            m_start, m_end = 1536, N - vocab_size  # 256 High-Z memory capacitors (= 512 window gates!)
            bw = 160
            gate_node = np.tile(np.arange(N), 2)
            D = N * gpn
            mask = torch.zeros(N, D, device=device, dtype=torch.float32)

            def allow(r0, r1, c0, c1):
                mask[r0:r1, c0:c1] = 1.0
                mask[r0:r1, N + c0:N + c1] = 1.0

            allow(vocab_size, m_end, 0, vocab_size)
            allow(vocab_size, f_end, vocab_size, f_end)
            allow(f_end, s_end, f_end, s_end)
            allow(f_end, s_end, vocab_size, vocab_size + bw)
            allow(vocab_size, f_end, f_end, f_end + bw)
            allow(m_start, m_end, m_start, m_end)
            allow(m_start, m_end, vocab_size, vocab_size + bw)
            allow(m_start, m_end, f_end, f_end + bw)
            allow(vocab_size, s_end, m_start, m_end)
            mask[N - vocab_size:, :] = 1.0
            self.organ_slices = dict(fast=(vocab_size, f_end), slow=(f_end, s_end), highz=(m_start, m_end))

        elif mode == "cmos_gpn4":
            # 4-Threshold Flash-ADC Analog Window Comparators (gates_per_node = 4):
            # 1,280 nodes x 4 gates = 5,120 gates (~7.85M active links, exact parameter match!)
            N, gpn, cap_min, cap_max = 1280, 4, 0.002, 2.0
            mid, bw = 640, 128
            gate_node = np.tile(np.arange(N), 4)
            D = N * gpn
            mask = torch.zeros(N, D, device=device, dtype=torch.float32)

            def allow4(r0, r1, c0, c1):
                for k in range(4):
                    mask[r0:r1, k * N + c0:k * N + c1] = 1.0

            allow4(vocab_size, N - vocab_size, 0, vocab_size)
            allow4(vocab_size, mid, vocab_size, mid)
            allow4(mid, N - vocab_size, mid, N - vocab_size)
            allow4(mid, N - vocab_size, vocab_size, vocab_size + bw)
            allow4(vocab_size, mid, mid, mid + bw)
            mask[N - vocab_size:, :] = 1.0
            self.organ_slices = dict(fast=(vocab_size, mid), slow=(mid, N - vocab_size))

        elif mode == "combo_33m":
            # Scaled 33M-class CMOS + High-Z 3-Organ Parallel Cortex (3,712 nodes x 2 = 7,424 gates, ~32.0M links!)
            N, gpn, cap_min, cap_max = 3712, 2, 0.002, 5.0
            f_end, s_end = 1536, 3072
            m_start, m_end = 3072, N - vocab_size  # 576 High-Z memory capacitors (= 1,152 window gates!)
            bw = 320
            gate_node = np.tile(np.arange(N), 2)
            D = N * gpn
            mask = torch.zeros(N, D, device=device, dtype=torch.float32)

            def allow(r0, r1, c0, c1):
                mask[r0:r1, c0:c1] = 1.0
                mask[r0:r1, N + c0:N + c1] = 1.0

            allow(vocab_size, m_end, 0, vocab_size)
            allow(vocab_size, f_end, vocab_size, f_end)
            allow(f_end, s_end, f_end, s_end)
            allow(f_end, s_end, vocab_size, vocab_size + bw)
            allow(vocab_size, f_end, f_end, f_end + bw)
            allow(m_start, m_end, m_start, m_end)
            allow(m_start, m_end, vocab_size, vocab_size + bw)
            allow(m_start, m_end, f_end, f_end + bw)
            allow(vocab_size, s_end, m_start, m_end)
            mask[N - vocab_size:, :] = 1.0
            self.organ_slices = dict(fast=(vocab_size, f_end), slow=(f_end, s_end), highz=(m_start, m_end))
        else:
            raise ValueError(mode)

        self.N = N
        self.gpn = gpn
        self.D = N * gpn
        self.cap_min = cap_min
        self.cap_max = cap_max
        self._log_span = math.log(cap_max / cap_min)

        self.gc = GateCircuit(N, gate_node, cap_min=cap_min, cap_max=cap_max, weight_dtype=torch.float32).to(device)
        self.gc.mask_up = mask
        self.gc.mask_dn = mask
        self.in_gain = nn.Parameter(torch.tensor(_logit(0.3 / K_MAX), dtype=torch.float64, device=device))
        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=device))

        # Parameter initialization tuned per-row to exact active fan-in!
        with torch.no_grad():
            fan_in = mask.sum(dim=1).clamp_min(1.0)  # (N,)
            # Target drive ~ 1.0 across active fan-in (when ~30% of gates are open)
            target_p = (1.0 / (0.3 * fan_in)).clamp(1e-5, 0.5)
            row_mean = torch.log(target_p / (1.0 - target_p)).unsqueeze(1)  # (N, 1)

            wu = row_mean + torch.randn(N, self.D, generator=g, device=device, dtype=torch.float32)
            wd = row_mean + torch.randn(N, self.D, generator=g, device=device, dtype=torch.float32)

            # High-Z sample-and-hold memory bank starts near-closed so idle tau_hold is 10s-100s!
            if "highz" in self.organ_slices:
                m0, m1 = self.organ_slices["highz"]
                wu[m0:m1] -= 3.0
                wd[m0:m1] -= 3.0

            # Input weights start briskly responsive ONLY on rising (+a) gates!
            # (Silent characters sit at v~0, so falling (-a) input gates are 100% open at rest
            # and must stay at tiny row_mean so 63 silent chars do not short-circuit every capacitor!)
            in_mean = _logit(0.3)
            wu[:, :vocab_size] = in_mean + torch.randn(N, vocab_size, generator=g, device=device, dtype=torch.float32)
            wd[:, :vocab_size] = in_mean + torch.randn(N, vocab_size, generator=g, device=device, dtype=torch.float32)
            if "highz" in self.organ_slices:
                m0, m1 = self.organ_slices["highz"]
                wu[m0:m1, :vocab_size] -= 2.5
                wd[m0:m1, :vocab_size] -= 2.5
                if gpn == 2:
                    wu[m0:m1, N:N + vocab_size] -= 2.5
                    wd[m0:m1, N:N + vocab_size] -= 2.5

            self.gc.w_up.copy_(wu)
            self.gc.w_dn.copy_(wd)

            # Complementary CMOS gate initialization for gpn=2, standard mixed polarity for gpn=1
            r1 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
            r2 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
            if gpn == 1:
                sign = torch.where(torch.rand(N, generator=g, device=device, dtype=torch.float64) < 0.5, -1.0, 1.0)
                sign[:vocab_size] = 1.0  # input gates always rising so silent chars stay closed at v=0!
                gain = sign * (6.0 + 6.0 * r1)
                self.gc.a.copy_(gain)
                thr = 0.3 + 0.4 * r2
                thr[:vocab_size] = 0.5
                self.gc.b.copy_(-gain * thr)
            elif gpn == 2:
                # Gate 0..N-1: rising (+a > 0), upper threshold in [0.45, 0.78]
                # Gate N..2N-1: falling (-a < 0), lower threshold in [0.22, 0.55]
                r3 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
                r4 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
                gain_pos = 6.0 + 6.0 * r1
                thr_hi = 0.45 + 0.33 * r2
                gain_neg = -(6.0 + 6.0 * r3)
                thr_lo = 0.22 + 0.33 * r4
                self.gc.a[:N].copy_(gain_pos)
                self.gc.b[:N].copy_(-gain_pos * thr_hi)
                self.gc.a[N:].copy_(gain_neg)
                self.gc.b[N:].copy_(-gain_neg * thr_lo)
            elif gpn == 4:
                # 4-Threshold Flash-ADC comparator bank per capacitor:
                # Bank 0: +a rising (thr 0.25..0.45), Bank 1: +a rising (thr 0.58..0.82)
                # Bank 2: -a falling (thr 0.18..0.42), Bank 3: -a falling (thr 0.55..0.75)
                specs = [(+1.0, 0.25, 0.45), (+1.0, 0.58, 0.82), (-1.0, 0.18, 0.42), (-1.0, 0.55, 0.75)]
                for bk, (sgn, t_lo, t_hi) in enumerate(specs):
                    rk1 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
                    rk2 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
                    gk = sgn * (7.0 + 6.0 * rk1)
                    tk = t_lo + (t_hi - t_lo) * rk2
                    self.gc.a[bk * N:(bk + 1) * N].copy_(gk)
                    self.gc.b[bk * N:(bk + 1) * N].copy_(-gk * tk)

            # Ungated bias/leak: normal 0.02 on fast/slow, near-zero High-Z (-10.0) on memory bank!
            self.gc.w_bias.fill_(_logit(0.02))
            self.gc.w_leak.fill_(_logit(0.02))
            if "highz" in self.organ_slices:
                m0, m1 = self.organ_slices["highz"]
                self.gc.w_bias[m0:m1].fill_(-10.0)
                self.gc.w_leak[m0:m1].fill_(-10.0)

            # Log-space capacitances per organ
            C_t = torch.empty(N, device=device, dtype=torch.float64)
            C_t[:vocab_size] = 0.0025
            f0, f1 = self.organ_slices["fast"]
            u_f = torch.rand(f1 - f0, generator=g, device=device, dtype=torch.float64)
            C_t[f0:f1] = torch.exp(math.log(0.003) + u_f * math.log(0.050 / 0.003))
            s0, s1 = self.organ_slices["slow"]
            u_s = torch.rand(s1 - s0, generator=g, device=device, dtype=torch.float64)
            s_max = 0.60 if "highz" in self.organ_slices else 1.80
            C_t[s0:s1] = torch.exp(math.log(0.040) + u_s * math.log(s_max / 0.040))
            if "highz" in self.organ_slices:
                m0, m1 = self.organ_slices["highz"]
                u_m = torch.rand(m1 - m0, generator=g, device=device, dtype=torch.float64)
                C_t[m0:m1] = torch.exp(math.log(0.50) + u_m * math.log(4.50 / 0.50))
            C_t[-vocab_size:] = 0.012
            u = (torch.log(C_t.clamp(cap_min * 1.02, cap_max * 0.98) / cap_min) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
            self.gc.c.copy_(torch.log(u / (1.0 - u)))

        self.active_links = int(2 * mask.sum().item() + 2 * N)

    def physical_fast(self, state_dtype=torch.float32):
        gc = self.gc
        Wu = (G_MAX * torch.sigmoid(gc.w_up)) * gc.mask_up
        Wd = (G_MAX * torch.sigmoid(gc.w_dn)) * gc.mask_dn
        W = torch.cat([Wu, Wd], dim=0).to(self.gemm_dtype)
        C = gc.cap_min * torch.exp(torch.sigmoid(gc.c) * self._log_span)
        up0 = gc.up_fixed + G_MAX * torch.sigmoid(gc.w_bias) * gc.bias_on
        dn0 = gc.dn_fixed + G_MAX * torch.sigmoid(gc.w_leak) * gc.leak_on
        C, up0, dn0 = C.to(state_dtype), up0.to(state_dtype), dn0.to(state_dtype)
        return Physical(W, gc.a.to(state_dtype), gc.b.to(state_dtype), C, up0, dn0, torch.cat([up0, dn0]), -1.0 / C)

    def one_pass_fast(self, P: Physical, v_gates: torch.Tensor, v: torch.Tensor, I: torch.Tensor, k: torch.Tensor):
        vg = v_gates if self.gpn == 1 else v_gates.repeat(1, self.gpn)
        s = torch.sigmoid(torch.addcmul(P.b, P.a, vg))
        if P.W.dtype == v.dtype:
            G = s @ P.W.T + P.g0
        else:
            G = (s.to(P.W.dtype) @ P.W.T).to(v.dtype) + P.g0
        up = G[:, :self.N]
        total = (up + G[:, self.N:]).clamp_min(_TINY)
        drive = up + I
        return torch.addcmul(v, torch.expm1(total * k), drive / total - v, value=-1.0)

    def step_exact(self, P: Physical, v: torch.Tensor, I: torch.Tensor, dt: float):
        v_mid = self.one_pass_fast(P, v, v, I, P.neg_inv_C * (0.5 * dt))
        return self.one_pass_fast(P, v_mid, v, I, P.neg_inv_C * dt)

    @torch.no_grad()
    def rest_state(self, B: int, dt: float = 0.01, n_steps: int = 30):
        P = self.physical_fast(state_dtype=torch.float32)
        v = torch.full((B, self.N), 0.5, device=P.C.device, dtype=torch.float32)
        I = torch.zeros_like(v)
        for _ in range(n_steps):
            v = self.step_exact(P, v, I, dt)
        return v

    def step_chunk(self, x, y, v, steps_per_char=2, dt=0.01, ckpt_seg: int = 0):
        P = self.physical_fast(state_dtype=v.dtype)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(v.dtype).expand(x.shape[0], 1)
        beta = self.beta.to(v.dtype)
        T = x.shape[1]
        if ckpt_seg <= 0:
            total = 0.0
            for t in range(T):
                I = torch.zeros_like(v)
                I.scatter_(1, x[:, t:t + 1], k)
                for _ in range(steps_per_char):
                    v = self.step_exact(P, v, I, dt)
                total = total + F.cross_entropy(beta * v[:, -self.V:], y[:, t], reduction="sum")
            return total / (x.numel() * math.log(2.0)), v

        # Segmented gradient checkpointing: cuts activation VRAM ~8x with identical gradients!
        from torch.utils.checkpoint import checkpoint
        total = 0.0
        for t0 in range(0, T, ckpt_seg):
            t1 = min(T, t0 + ckpt_seg)
            xs, ys = x[:, t0:t1], y[:, t0:t1]

            def run_seg(v_in, _xs, _ys, _W, _a, _b, _C, _g0, _negC, _k, _beta):
                P_s = Physical(_W, _a, _b, _C, P.up0, P.dn0, _g0, _negC)
                vv = v_in
                acc = torch.zeros((), device=v_in.device, dtype=v_in.dtype)
                for j in range(_xs.shape[1]):
                    I = torch.zeros_like(vv)
                    I.scatter_(1, _xs[:, j:j + 1], _k)
                    for _ in range(steps_per_char):
                        vv = self.step_exact(P_s, vv, I, dt)
                    acc = acc + F.cross_entropy(_beta * vv[:, -self.V:], _ys[:, j], reduction="sum")
                return vv, acc

            v, seg_loss = checkpoint(
                run_seg, v, xs, ys, P.W, P.a, P.b, P.C, P.g0, P.neg_inv_C, k, beta,
                use_reentrant=False,
            )
            total = total + seg_loss
        return total / (x.numel() * math.log(2.0)), v

    @torch.no_grad()
    def apply_decoupled_sparse_prior(self, current_lr_2d: float):
        """Guardrail 1 done right: decoupled AdamW-style decay toward w_off (NOT 0.0 and NOT coupled L1!)."""
        if self.sparse_prior_wd <= 0.0:
            return
        decay = current_lr_2d * self.sparse_prior_wd
        m = self.gc.mask_up
        for w in (self.gc.w_up, self.gc.w_dn):
            w.sub_((w - self.w_off) * (decay * m))

    @torch.no_grad()
    def eval_stream(self, ids, dev, steps_per_char, dt, B=64, L=50):
        P = self.physical_fast(state_dtype=torch.float32)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(torch.float32).expand(B, 1)
        beta = self.beta.to(torch.float32)
        v = self.rest_state(B)
        bits, n = 0.0, 0
        for x, y in stream_batches(ids, B, L):
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            tot = 0.0
            for t in range(x.shape[1]):
                I = torch.zeros_like(v)
                I.scatter_(1, x[:, t:t + 1], k)
                for _ in range(steps_per_char):
                    v = self.step_exact(P, v, I, dt)
                tot = tot + F.cross_entropy(beta * v[:, -self.V:], y[:, t], reduction="sum")
            bits += (tot / (x.numel() * math.log(2.0))).item() * x.numel()
            n += x.numel()
        return bits / n

    @torch.no_grad()
    def generate_text(self, vocab, prompt, n_chars=300, temperature=0.8, steps_per_char=4, dt=0.005, seed=42):
        dev = self.beta.device
        g = torch.Generator(device=dev).manual_seed(seed)
        v = self.rest_state(1)
        P = self.physical_fast(state_dtype=v.dtype)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(v.dtype)
        out = vocab.encode(prompt).tolist()
        n_prompt = len(out)
        for i in range(n_prompt + n_chars - 1):
            I = torch.zeros_like(v)
            I[0, out[i]] = k
            for _ in range(steps_per_char):
                v = self.step_exact(P, v, I, dt)
            if i >= n_prompt - 1:
                p = torch.softmax(self.beta.to(v.dtype) * v[:, -self.V:] / temperature, dim=-1)
                out.append(int(torch.multinomial(p, 1, generator=g)))
        return vocab.decode(out)

    @torch.no_grad()
    def diag_summary(self):
        P = self.physical_fast(state_dtype=torch.float32)
        # Measure active links only
        m = self.gc.mask_up.bool()
        Wu = (G_MAX * torch.sigmoid(self.gc.w_up))[m]
        Wd = (G_MAX * torch.sigmoid(self.gc.w_dn))[m]
        G_all = torch.cat([Wu, Wd])
        # Measure effective resting time constants tau = C / g_tot at rest state!
        v0 = self.rest_state(1)
        vg = v0 if self.gpn == 1 else v0.repeat(1, self.gpn)
        s = torch.sigmoid(torch.addcmul(P.b, P.a, vg))
        G = (s.to(P.W.dtype) @ P.W.T).to(torch.float32) + P.g0
        g_tot = (G[0, :self.N] + G[0, self.N:]).clamp_min(1e-6)
        tau_ms = (P.C / g_tot).cpu().numpy() * 1000.0
        C_ms = P.C.cpu().numpy() * 1000.0
        out = dict(
            beta=round(float(self.beta.item()), 3),
            in_gain_k=round(float((K_MAX * torch.sigmoid(self.in_gain)).item()), 4),
            mean_G=round(float(G_all.mean().item()), 6),
            frac_gt_1e2=round(float((G_all > 1e-2).float().mean().item()), 5),
            C_ms=dict(p10=round(float(np.quantile(C_ms, 0.1)), 1),
                      p50=round(float(np.quantile(C_ms, 0.5)), 1),
                      p90=round(float(np.quantile(C_ms, 0.9)), 1),
                      p99=round(float(np.quantile(C_ms, 0.99)), 1)),
            tau_rest_ms=dict(p10=round(float(np.quantile(tau_ms, 0.1)), 1),
                             p50=round(float(np.quantile(tau_ms, 0.5)), 1),
                             p90=round(float(np.quantile(tau_ms, 0.9)), 1),
                             p99=round(float(np.quantile(tau_ms, 0.99)), 1)),
        )
        if "highz" in self.organ_slices:
            m0, m1 = self.organ_slices["highz"]
            out["highz_tau_rest_ms"] = dict(
                p50=round(float(np.quantile(tau_ms[m0:m1], 0.5)), 1),
                p90=round(float(np.quantile(tau_ms[m0:m1], 0.9)), 1),
                p99=round(float(np.quantile(tau_ms[m0:m1], 0.99)), 1),
            )
            out["highz_mean_gtot"] = round(float(g_tot[m0:m1].mean().item()), 5)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["sparse_prior", "cmos_multigate", "highz_3organ", "combo", "cmos_gpn4", "combo_33m"])
    ap.add_argument("--name", default="")
    ap.add_argument("--passes", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sparse-wd", type=float, default=0.0)
    ap.add_argument("--w-off", type=float, default=-8.5)
    ap.add_argument("--lr-1d-ratio", type=float, default=0.5)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--ckpt-seg", type=int, default=0)
    ap.add_argument("--save-ckpt", action="store_true")
    a = ap.parse_args()
    if a.mode == "combo_33m" and a.ckpt_seg == 0:
        a.ckpt_seg = 5

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)

    # Default Guardrail 1 settings for sparse_prior mode
    if a.mode == "sparse_prior" and a.sparse_wd == 0.0:
        a.sparse_wd = 0.015
        a.lr_1d_ratio = 0.333  # 3x slower (a, b, c) LR!

    name = a.name or f"exp6_{a.mode}_s{a.seed}"
    gemm_dtype = torch.bfloat16 if a.bf16 else torch.float32

    text = load_text(TEXT_PATH)
    train_text, held_text = split_text(text)
    vocab = Vocab.build(train_text, 64)
    train_ids = vocab.encode(train_text)
    held_ids = vocab.encode(held_text)[:300_000]
    floor = floor_bits(train_ids, held_ids, vocab.size)

    B, L = 256, 50
    steps = [2, 4]
    char_s = 0.020
    per_pass = n_batches(len(train_ids), B, L)
    planned = int(round(a.passes * per_pass))
    pick = np.random.default_rng(a.seed).integers(0, len(steps), planned + 1)

    model = CircuitNativeLM(
        vocab.size, a.mode, seed=a.seed, device=dev, gemm_dtype=gemm_dtype,
        sparse_prior_wd=a.sparse_wd, w_off=a.w_off,
    )
    lr_2d = 0.02
    lr_1d_slow = lr_2d * a.lr_1d_ratio
    opt = torch.optim.Adam([
        {"params": [model.gc.w_up, model.gc.w_dn], "lr": lr_2d, "base_lr": lr_2d},
        {"params": [model.gc.a, model.gc.b, model.gc.c], "lr": lr_1d_slow, "base_lr": lr_1d_slow},
        {"params": [model.gc.w_bias, model.gc.w_leak, model.in_gain, model.beta], "lr": lr_2d, "base_lr": lr_2d},
    ])

    print(f"[{name}] mode={a.mode} N={model.N} D={model.D} (gpn={model.gpn}) "
          f"active_links={model.active_links:,} sparse_wd={a.sparse_wd} lr_1d_ratio={a.lr_1d_ratio} "
          f"dtype={gemm_dtype} planned={planned}", flush=True)
    print(f"  init diag: {model.diag_summary()}", flush=True)

    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    updates, done, next_eval = 0, False, per_pass
    recent = collections.deque(maxlen=25)
    history = []

    while not done:
        v = model.rest_state(B)
        for x, y in stream_batches(train_ids, B, L):
            if updates >= planned:
                done = True
                break
            frac = updates / max(1, planned)
            decay = 1.0 if frac < 0.8 else 0.5 * (1.0 + math.cos(math.pi * (frac - 0.8) / 0.2))
            scale = 0.1 + 0.9 * decay
            for grp in opt.param_groups:
                grp["lr"] = grp["base_lr"] * scale

            x_t = torch.from_numpy(x).to(dev, non_blocking=True)
            y_t = torch.from_numpy(y).to(dev, non_blocking=True)
            s_char = int(steps[pick[updates]])
            opt.zero_grad(set_to_none=True)
            loss, v = model.step_chunk(x_t, y_t, v, steps_per_char=s_char, dt=char_s / s_char, ckpt_seg=a.ckpt_seg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.apply_decoupled_sparse_prior(opt.param_groups[0]["lr"])
            v = v.detach()
            updates += 1
            recent.append(loss.item())

            if updates % 200 == 0 or updates == planned:
                el = time.perf_counter() - t0
                cps = updates * B * L / max(el, 1e-6)
                print(f"  [{name}] upd {updates:4d}/{planned} ({updates/per_pass:.2f}p) "
                      f"train={np.mean(recent):.3f} bpc | {cps:,.0f} c/s | {el:.0f}s", flush=True)

            if updates >= next_eval or updates == planned:
                hb = model.eval_stream(held_ids, dev, steps_per_char=4, dt=char_s / 4)
                el = time.perf_counter() - t0
                diag = model.diag_summary()
                history.append(dict(
                    passes=round(updates / per_pass, 3),
                    updates=updates,
                    train_bits=float(np.mean(recent)),
                    held_out_bits=float(hb),
                    seconds=el,
                    diag=diag,
                ))
                print(f"  >>> [{name}] pass {updates/per_pass:.2f}: held_out={hb:.3f} bpc ({el:.0f}s) | {diag}",
                      flush=True)
                next_eval += per_pass

    # Final evaluation across 2, 4, 6, 8 steps/char (tests step invariance + "thinking time"!)
    eval_by_s = {}
    for s_char in (2, 4, 6, 8):
        eval_by_s[str(s_char)] = float(model.eval_stream(held_ids, dev, steps_per_char=s_char, dt=char_s / s_char))
    b4, b8 = eval_by_s["4"], eval_by_s["8"]
    step_delta = abs(b8 - b4)
    allowed = 0.1 * (floor["letter_pairs"] - b4)
    step_ok = step_delta <= allowed

    sample = model.generate_text(vocab, "Once upon a time", n_chars=300, steps_per_char=4, dt=char_s / 4)
    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0

    report = dict(
        name=name,
        mode=a.mode,
        nodes=model.N,
        gates=model.D,
        gates_per_node=model.gpn,
        active_links=model.active_links,
        sparse_prior_wd=a.sparse_wd,
        w_off=a.w_off,
        lr_1d_ratio=a.lr_1d_ratio,
        gemm_dtype=str(gemm_dtype),
        seed=a.seed,
        passes=a.passes,
        floor=floor,
        history=history,
        held_out_by_steps_per_char=eval_by_s,
        held_out_bits=b4,
        held_out_bits_half_step=b8,
        step_delta=step_delta,
        step_allowed=allowed,
        step_check_passed=step_ok,
        seconds=elapsed,
        chars_per_second=updates * B * L / max(elapsed, 1e-6),
        peak_GB=peak_gb,
        final_diag=model.diag_summary(),
        sample=sample,
    )
    out_path = ROOT / "runs" / f"{name}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if a.save_ckpt:
        ckpt_path = ROOT / "runs" / f"{name}.pt"
        torch.save(dict(state=model.state_dict(), mode=a.mode, vocab=vocab.chars, report=report), ckpt_path)
    print(f"\n=== DONE [{name}] 2/4/6/8-step: {eval_by_s['2']:.3f} / {b4:.3f} / {eval_by_s['6']:.3f} / {b8:.3f} bpc "
          f"| 4->8 delta={step_delta:.3f} (<= {allowed:.3f}: {'PASS' if step_ok else 'FAIL'}) "
          f"| {elapsed/60:.1f} min | peak {peak_gb:.2f} GB ===", flush=True)
    print(f"Sample:\n{sample[:240]}\n", flush=True)


if __name__ == "__main__":
    main()
