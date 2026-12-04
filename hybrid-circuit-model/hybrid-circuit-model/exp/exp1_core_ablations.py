"""Track 1 Core Circuit Scaling & Architecture Ablations on locked TinyStories-valid.txt.

Runs apples-to-apples comparisons against the locked pilot_circuit (2,048 nodes, 8.14M params,
1.381 bpc, 4->8 step delta 0.141) and main_circuit (4,096 nodes, 33.05M params, 1.283-1.298 bpc):

  --mode logcap_splitlr   Flat N-node circuit with log-space C (cap_max=2.0s), 2x slower (a,b,c) LR, l1_g=0
  --mode 3organ_hier      3-organ hierarchical block-sparse circuit (3x1024=3072 nodes, ~8.2M links,
                          fast->mid->slow timescales + narrow gated-rail forward/skip/feedback buses)
  --mode muon_2048        Muon (5-step Newton-Schulz orthogonalized momentum) on 2D w_up/w_dn + Adam on 1D
  --mode 4organ_33m       4-organ hierarchical block-sparse circuit (4x2048=8192 nodes, ~33M links, BF16 GEMM)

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
from lang.circuit_lm import CircuitLM  # noqa: E402
from model.circuit import G_MAX, K_MAX, V_S  # noqa: E402
from model.gpu_circuit import GateCircuit, Physical, _logit  # noqa: E402

DATA = ROOT.parents[2] / "data"
TEXT_PATH = DATA / "tinystories" / "TinyStories-valid.txt"
_TINY = 1e-30


# ---------------------------------------------------------------------------
# 1. Clean Log-Space Capacitance Flat Circuit (no coupled L1(G))
# ---------------------------------------------------------------------------
class CleanLogCapLM(CircuitLM):
    def __init__(self, vocab_size, nodes, seed=42, cap_min=0.002, cap_max=2.0, in_drive=0.3, slow_share=0.18,
                 device="cpu", gemm_dtype=torch.float32):
        # Initialize via base CircuitLM with cap_max=0.5 for exact fast-node baseline distribution,
        # then remap slow nodes smoothly up into [0.05s, cap_max] in log-space.
        super().__init__(vocab_size, nodes, seed=seed, cap_min=cap_min, cap_max=cap_max,
                         in_drive=in_drive, slow_share=slow_share, device=device)
        self.gemm_dtype = gemm_dtype
        self._log_span = math.log(cap_max / cap_min)
        g = torch.Generator(device=device).manual_seed(seed + 77)
        with torch.no_grad():
            # Target physical C in log space:
            # - input nodes (0..V): fast ~2.5 ms
            # - fast hidden/output nodes: log-uniform-ish around 8-35 ms
            # - slow_share hidden nodes: log-spread across 60 ms .. 1.6 s (multi-sentence horizon!)
            C_target = torch.empty(nodes, device=device, dtype=torch.float64)
            C_target[:vocab_size] = 0.0025
            n_rest = nodes - vocab_size
            # Fast nodes: median ~14 ms
            log_fast = math.log(0.014) + 0.65 * torch.randn(n_rest, generator=g, device=device, dtype=torch.float64)
            C_target[vocab_size:] = torch.exp(log_fast).clamp(cap_min * 1.05, cap_max * 0.95)
            # Slow context nodes (from hidden pool, excluding output nodes)
            n_hid = nodes - 2 * vocab_size
            slow_idx = vocab_size + torch.randperm(n_hid, generator=g, device=device)[: int(slow_share * n_hid)]
            u_slow = torch.rand(len(slow_idx), generator=g, device=device, dtype=torch.float64)
            C_target[slow_idx] = torch.exp(math.log(0.06) + u_slow * math.log(1.6 / 0.06)).clamp(cap_min * 1.05, cap_max * 0.95)
            # Output nodes: fast (~8-20 ms) so they track every 20 ms character crisply
            log_out = math.log(0.012) + 0.3 * torch.randn(vocab_size, generator=g, device=device, dtype=torch.float64)
            C_target[-vocab_size:] = torch.exp(log_out).clamp(cap_min * 1.05, 0.08)

            u = (torch.log(C_target / cap_min) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
            self.gc.c.copy_(torch.log(u / (1.0 - u)))

    def physical_fast(self, state_dtype=torch.float32):
        gc = self.gc
        Wu = G_MAX * torch.sigmoid(gc.w_up)
        Wd = G_MAX * torch.sigmoid(gc.w_dn)
        if gc.mask_up is not None:
            Wu, Wd = Wu * gc.mask_up.to(Wu.dtype), Wd * gc.mask_dn.to(Wd.dtype)
        W = torch.cat([Wu, Wd], dim=0).to(self.gemm_dtype)
        C = gc.cap_min * torch.exp(torch.sigmoid(gc.c) * self._log_span)
        up0 = gc.up_fixed + G_MAX * torch.sigmoid(gc.w_bias) * gc.bias_on
        dn0 = gc.dn_fixed + G_MAX * torch.sigmoid(gc.w_leak) * gc.leak_on
        C, up0, dn0 = C.to(state_dtype), up0.to(state_dtype), dn0.to(state_dtype)
        return Physical(W, gc.a.to(state_dtype), gc.b.to(state_dtype), C, up0, dn0, torch.cat([up0, dn0]), -1.0 / C)

    def step_chunk(self, x, y, v, steps_per_char=2, dt=0.01):
        P = self.physical_fast(state_dtype=v.dtype)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(v.dtype).expand(x.shape[0], 1)
        beta = self.beta.to(v.dtype)
        total = 0.0
        for t in range(x.shape[1]):
            I = torch.zeros_like(v)
            I.scatter_(1, x[:, t:t+1], k)
            for _ in range(steps_per_char):
                v = self.gc.step(v, I, dt, P)
            total = total + F.cross_entropy(beta * v[:, -self.V:], y[:, t], reduction="sum")
        return total / (x.numel() * math.log(2.0)), v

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
                I.scatter_(1, x[:, t:t+1], k)
                for _ in range(steps_per_char):
                    v = self.gc.step(v, I, dt, P)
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
                v = self.gc.step(v, I, dt, P)
            if i >= n_prompt - 1:
                p = torch.softmax(self.beta.to(v.dtype) * v[:, -self.V:] / temperature, dim=-1)
                out.append(int(torch.multinomial(p, 1, generator=g)))
        return vocab.decode(out)

    @torch.no_grad()
    def diag_summary(self):
        P = self.physical_fast(state_dtype=torch.float32)
        Wu = G_MAX * torch.sigmoid(self.gc.w_up[self.V:])
        Wd = G_MAX * torch.sigmoid(self.gc.w_dn[self.V:])
        W = torch.cat([Wu, Wd], dim=0)
        C = P.C[self.V:].cpu().numpy()
        return dict(
            beta=float(self.beta.item()),
            in_gain_k=float((K_MAX * torch.sigmoid(self.in_gain)).item()),
            mean_G=float(W.mean().item()),
            frac_gt_1e2=float((W > 0.01).float().mean().item()),
            C_ms=dict(p10=float(np.quantile(C, 0.1)*1000), p50=float(np.quantile(C, 0.5)*1000),
                      p90=float(np.quantile(C, 0.9)*1000), p99=float(np.quantile(C, 0.99)*1000)),
        )


# ---------------------------------------------------------------------------
# 2. Hierarchical Block-Sparse Multi-Organ Conductance Circuit
# ---------------------------------------------------------------------------
class MultiOrganCircuitLM(nn.Module):
    """K dense conductance organs linked ONLY by narrow gated-rail buses (zero plain cross-organ links!).

    Every node obeys the exact same continuous-time ODE as GateCircuit:
        C_i dv_i/dt = g_up_i (V_S - v_i) - g_dn_i v_i + I_i
    with exact exponential midpoint step.
    Because inter-organ links are strictly gated-rail (source organ drives gate signals only,
    drawing zero current), the global ODE decomposes into exact per-organ matrix multiplies plus
    narrow cross-organ bus matrix multiplies — enabling horizontal growth and multi-stage depth!
    """

    def __init__(self, vocab_size: int, organ_sizes: list[int], bus_spec: list[tuple[int, int, int]],
                 organ_cap_ranges: list[tuple[float, float]], seed: int = 42, device: str = "cpu",
                 gemm_dtype=torch.float32, cap_min: float = 0.002, cap_max: float = 2.0):
        super().__init__()
        self.V = int(vocab_size)
        self.organ_sizes = list(organ_sizes)
        self.K = len(organ_sizes)
        self.bus_spec = list(bus_spec)  # list of (src_organ, dst_organ, bus_width)
        self.gemm_dtype = gemm_dtype
        self.cap_min = cap_min
        self.cap_max = cap_max
        self._log_span = math.log(cap_max / cap_min)

        g = torch.Generator(device=device).manual_seed(seed)

        # Intra-organ parameters
        self.w_up = nn.ParameterList()
        self.w_dn = nn.ParameterList()
        self.a = nn.ParameterList()
        self.b = nn.ParameterList()
        self.c = nn.ParameterList()
        self.w_bias = nn.ParameterList()
        self.w_leak = nn.ParameterList()

        for k, nk in enumerate(self.organ_sizes):
            # Target ~1.0 drive per node at init across intra-organ gates
            mean_w = _logit(min(0.5, 0.7 / (0.3 * nk)))
            wu = torch.empty(nk, nk, device=device, dtype=torch.float32).normal_(mean_w, 1.0, generator=g)
            wd = torch.empty(nk, nk, device=device, dtype=torch.float32).normal_(mean_w, 1.0, generator=g)
            if k == 0:
                # Input nodes 0..V-1 in Organ 0 drive strong initial links into Organ 0
                wu[:, :self.V] = _logit(0.3) + torch.randn(nk, self.V, generator=g, device=device, dtype=torch.float32)
                wd[:, :self.V] = _logit(0.3) + torch.randn(nk, self.V, generator=g, device=device, dtype=torch.float32)

            self.w_up.append(nn.Parameter(wu))
            self.w_dn.append(nn.Parameter(wd))

            r1 = torch.rand(nk, generator=g, device=device, dtype=torch.float64)
            r2 = torch.rand(nk, generator=g, device=device, dtype=torch.float64)
            r3 = torch.rand(nk, generator=g, device=device, dtype=torch.float64)
            sign = torch.where(r1 < 0.5, -1.0, 1.0)
            gain = sign * (6.0 + 6.0 * r2)
            bias = -gain * (0.3 + 0.4 * r3)
            if k == 0:
                gain[:self.V] = 12.0
                bias[:self.V] = -6.0
            self.a.append(nn.Parameter(gain))
            self.b.append(nn.Parameter(bias))

            # Log-space capacitance target within this organ's timescale band!
            c_lo, c_hi = organ_cap_ranges[k]
            u_c = torch.rand(nk, generator=g, device=device, dtype=torch.float64)
            C_t = torch.exp(math.log(c_lo) + u_c * math.log(c_hi / c_lo))
            if k == 0:
                C_t[:self.V] = 0.0025  # fast input nodes
            if k == self.K - 1:
                # Output nodes (last V nodes of final organ) are fast (~10 ms) to track 20 ms chars crisply!
                C_t[-self.V:] = torch.exp(math.log(0.010) + 0.25 * torch.randn(self.V, generator=g, device=device, dtype=torch.float64)).clamp(0.003, 0.04)
            u_norm = (torch.log(C_t / cap_min) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
            self.c.append(nn.Parameter(torch.log(u_norm / (1.0 - u_norm))))

            wb = torch.full((nk,), _logit(0.02), device=device, dtype=torch.float64)
            wl = torch.full((nk,), _logit(0.02), device=device, dtype=torch.float64)
            if k == 0:
                wl[:self.V] = _logit(0.9)
            self.w_bias.append(nn.Parameter(wb))
            self.w_leak.append(nn.Parameter(wl))

        # Inter-organ narrow gated-rail buses: source organ's first `width` non-input nodes gate dst organ!
        # (For Organ 0, skip the 64 input nodes so buses carry learned Organ 0 representations;
        #  for the last organ, skip the last 64 output nodes.)
        self.bus_w_up = nn.ParameterList()
        self.bus_w_dn = nn.ParameterList()
        self.bus_src_slices = []
        for src, dst, width in self.bus_spec:
            n_dst = self.organ_sizes[dst]
            start = self.V if src == 0 else 0
            assert start + width <= self.organ_sizes[src] - (self.V if src == self.K - 1 else 0)
            self.bus_src_slices.append((start, start + width))
            # Bus drive ~0.5 at init so cross-organ communication flows from step 0
            mean_b = _logit(min(0.5, 0.5 / (0.3 * width)))
            bwu = torch.empty(n_dst, width, device=device, dtype=torch.float32).normal_(mean_b, 1.0, generator=g)
            bwd = torch.empty(n_dst, width, device=device, dtype=torch.float32).normal_(mean_b, 1.0, generator=g)
            self.bus_w_up.append(nn.Parameter(bwu))
            self.bus_w_dn.append(nn.Parameter(bwd))

        # Input row mask for Organ 0 (nothing gates input nodes 0..V-1)
        m0 = torch.ones(self.organ_sizes[0], 1, device=device, dtype=torch.float32)
        m0[:self.V] = 0.0
        self.register_buffer("mask_o0", m0)
        b0_on = torch.ones(self.organ_sizes[0], device=device, dtype=torch.float64)
        b0_on[:self.V] = 0.0
        self.register_buffer("bias_on_o0", b0_on)

        self.in_gain = nn.Parameter(torch.zeros((), device=device, dtype=torch.float64))
        self.beta = nn.Parameter(torch.tensor(8.0, device=device, dtype=torch.float64))

    def param_groups_split(self, lr_2d: float, lr_1d_ratio: float = 0.5):
        p2d = list(self.w_up) + list(self.w_dn) + list(self.bus_w_up) + list(self.bus_w_dn)
        p1d_slow = list(self.a) + list(self.b) + list(self.c)
        p1d_fast = list(self.w_bias) + list(self.w_leak) + [self.in_gain, self.beta]
        return [
            {"params": p2d, "lr": lr_2d, "weight_decay": 0.0},
            {"params": p1d_slow, "lr": lr_2d * lr_1d_ratio, "weight_decay": 0.0},
            {"params": p1d_fast, "lr": lr_2d, "weight_decay": 0.0},
        ]

    @property
    def total_nodes(self):
        return sum(self.organ_sizes)

    @property
    def trainable_params(self):
        return sum(p.numel() for p in self.parameters())

    def rest_state(self, B: int, dtype=torch.float32):
        dev = self.beta.device
        vs = [torch.full((B, nk), 0.5, dtype=dtype, device=dev) for nk in self.organ_sizes]
        vs[0][:, :self.V] = 0.0
        return vs

    def _physical(self, state_dtype=torch.float32):
        organs = []
        for k in range(self.K):
            Wu = G_MAX * torch.sigmoid(self.w_up[k])
            Wd = G_MAX * torch.sigmoid(self.w_dn[k])
            if k == 0:
                Wu = Wu * self.mask_o0
                Wd = Wd * self.mask_o0
            W = torch.cat([Wu, Wd], dim=0).to(self.gemm_dtype)
            C = self.cap_min * torch.exp(torch.sigmoid(self.c[k]) * self._log_span)
            up0 = G_MAX * torch.sigmoid(self.w_bias[k]) * (self.bias_on_o0 if k == 0 else 1.0)
            dn0 = G_MAX * torch.sigmoid(self.w_leak[k])
            C, up0, dn0 = C.to(state_dtype), up0.to(state_dtype), dn0.to(state_dtype)
            organs.append((W, self.a[k].to(state_dtype), self.b[k].to(state_dtype), C, torch.cat([up0, dn0]), -1.0 / C))

        buses = []
        for idx, (src, dst, width) in enumerate(self.bus_spec):
            Wu = G_MAX * torch.sigmoid(self.bus_w_up[idx])
            Wd = G_MAX * torch.sigmoid(self.bus_w_dn[idx])
            if dst == 0:
                Wu = Wu * self.mask_o0
                Wd = Wd * self.mask_o0
            W = torch.cat([Wu, Wd], dim=0).to(self.gemm_dtype)
            buses.append((src, dst, self.bus_src_slices[idx], W))
        return organs, buses

    def _one_pass(self, organs, buses, v_gates, vs, I0, dt):
        # Compute gate signals for every organ at v_gates
        s_list = [torch.sigmoid(torch.addcmul(organs[k][2], organs[k][1], v_gates[k])) for k in range(self.K)]
        s_gemm = [s.to(self.gemm_dtype) for s in s_list]

        # Intra-organ conductances
        G_list = []
        for k in range(self.K):
            W, _, _, _, g0, _ = organs[k]
            G_k = (s_gemm[k] @ W.T).to(vs[k].dtype) + g0
            G_list.append(G_k)

        # Accumulate cross-organ gated-rail bus conductances
        for src, dst, (s0, s1), Wb in buses:
            G_list[dst] = G_list[dst] + (s_gemm[src][:, s0:s1] @ Wb.T).to(vs[dst].dtype)

        # Exact exponential update per organ
        v_next = []
        for k in range(self.K):
            nk = self.organ_sizes[k]
            neg_inv_C = organs[k][5]
            up = G_list[k][:, :nk]
            tot = (up + G_list[k][:, nk:]).clamp_min(_TINY)
            drive = (up + I0) if (k == 0 and I0 is not None) else up
            v_next.append(torch.addcmul(vs[k], torch.expm1(tot * (neg_inv_C * dt)), drive / tot - vs[k], value=-1.0))
        return v_next

    def step_organs(self, organs, buses, vs, I0, dt):
        v1 = self._one_pass(organs, buses, vs, vs, I0, dt)
        v_mid = [torch.lerp(a, b, 0.5) for a, b in zip(vs, v1)]
        return self._one_pass(organs, buses, v_mid, vs, I0, dt)

    def step_chunk(self, x, y, vs, steps_per_char=2, dt=0.01):
        organs, buses = self._physical(state_dtype=vs[0].dtype)
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).to(vs[0].dtype).expand(x.shape[0], 1)
        beta = self.beta.to(vs[0].dtype)
        total = 0.0
        for t in range(x.shape[1]):
            I0 = torch.zeros_like(vs[0])
            I0.scatter_(1, x[:, t:t+1], k_in)
            for _ in range(steps_per_char):
                vs = self.step_organs(organs, buses, vs, I0, dt)
            total = total + F.cross_entropy(beta * vs[-1][:, -self.V:], y[:, t], reduction="sum")
        return total / (x.numel() * math.log(2.0)), vs

    @torch.no_grad()
    def eval_stream(self, ids, dev, steps_per_char, dt, B=64, L=50):
        organs, buses = self._physical(state_dtype=torch.float32)
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).to(torch.float32).expand(B, 1)
        beta = self.beta.to(torch.float32)
        vs = self.rest_state(B)
        bits, n = 0.0, 0
        for x, y in stream_batches(ids, B, L):
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            tot = 0.0
            for t in range(x.shape[1]):
                I0 = torch.zeros_like(vs[0])
                I0.scatter_(1, x[:, t:t+1], k_in)
                for _ in range(steps_per_char):
                    vs = self.step_organs(organs, buses, vs, I0, dt)
                tot = tot + F.cross_entropy(beta * vs[-1][:, -self.V:], y[:, t], reduction="sum")
            bits += (tot / (x.numel() * math.log(2.0))).item() * x.numel()
            n += x.numel()
        return bits / n

    @torch.no_grad()
    def generate_text(self, vocab, prompt, n_chars=300, temperature=0.8, steps_per_char=4, dt=0.005, seed=42):
        dev = self.beta.device
        g = torch.Generator(device=dev).manual_seed(seed)
        vs = self.rest_state(1)
        organs, buses = self._physical(state_dtype=vs[0].dtype)
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).to(vs[0].dtype)
        out = vocab.encode(prompt).tolist()
        n_prompt = len(out)
        for i in range(n_prompt + n_chars - 1):
            I0 = torch.zeros_like(vs[0])
            I0[0, out[i]] = k_in
            for _ in range(steps_per_char):
                vs = self.step_organs(organs, buses, vs, I0, dt)
            if i >= n_prompt - 1:
                p = torch.softmax(self.beta.to(vs[0].dtype) * vs[-1][:, -self.V:] / temperature, dim=-1)
                out.append(int(torch.multinomial(p, 1, generator=g)))
        return vocab.decode(out)

    @torch.no_grad()
    def diag_summary(self):
        organs, _ = self._physical(state_dtype=torch.float32)
        c_by_organ = {}
        for k in range(self.K):
            C = organs[k][3].cpu().numpy() * 1000.0
            c_by_organ[f"organ{k}_C_ms"] = dict(p10=round(float(np.quantile(C, 0.1)), 1),
                                                p50=round(float(np.quantile(C, 0.5)), 1),
                                                p90=round(float(np.quantile(C, 0.9)), 1))
        bus_g = [round(float(torch.sigmoid(w).mean().item()), 5) for w in self.bus_w_up]
        return dict(beta=round(float(self.beta.item()), 3),
                    in_gain_k=round(float((K_MAX * torch.sigmoid(self.in_gain)).item()), 4),
                    bus_mean_G_up=bus_g, **c_by_organ)


# ---------------------------------------------------------------------------
# 3. Clean Muon Optimizer (Newton-Schulz orthogonalized momentum for 2D matrices)
# ---------------------------------------------------------------------------
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon2D(torch.optim.Optimizer):
    """Muon with Nesterov momentum for 2D conductance matrices (zero weight decay)."""

    def __init__(self, params, lr=0.25, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(beta).add_(g)
                upd = g.add(buf, alpha=beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                # Scale by sqrt(max(1, rows/cols)) so RMS matches standard Muon convention
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(orth, alpha=-lr * scale)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["logcap_splitlr", "3organ_hier", "muon_2048", "parallel_2organ", "parallel_2organ_33m", "4organ_33m", "flat_4096_bf16"])
    ap.add_argument("--name", default="")
    ap.add_argument("--passes", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true", help="Use BF16 matmul with FP32 state")
    ap.add_argument("--muon-lr", type=float, default=0.35)
    ap.add_argument("--save-ckpt", action="store_true")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    name = a.name or f"exp1_{a.mode}_s{a.seed}"
    gemm_dtype = torch.bfloat16 if (a.bf16 or a.mode == "4organ_33m") else torch.float32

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

    opts = []
    if a.mode == "logcap_splitlr":
        model = CleanLogCapLM(vocab.size, 2048, seed=a.seed, cap_min=0.002, cap_max=2.0, device=dev, gemm_dtype=gemm_dtype)
        p2d = [model.gc.w_up, model.gc.w_dn]
        p1d_slow = [model.gc.a, model.gc.b, model.gc.c]
        p1d_fast = [model.gc.w_bias, model.gc.w_leak, model.in_gain, model.beta]
        opt = torch.optim.Adam([
            {"params": p2d, "lr": 0.02, "base_lr": 0.02},
            {"params": p1d_slow, "lr": 0.01, "base_lr": 0.01},
            {"params": p1d_fast, "lr": 0.02, "base_lr": 0.02},
        ])
        opts = [opt]
        total_params = sum(p.numel() for p in model.parameters())
        total_nodes = 2048
    elif a.mode == "3organ_hier":
        # 3 organs x 1024 = 3072 nodes, ~8.2M params (matched to 2048 flat!)
        bus_spec = [
            (0, 1, 256),  # fast -> mid
            (1, 2, 256),  # mid -> slow/readout
            (0, 2, 192),  # fast -> slow skip
            (2, 1, 128),  # slow -> mid feedback
            (1, 0, 128),  # mid -> fast feedback
        ]
        cap_ranges = [(0.003, 0.06), (0.012, 0.35), (0.04, 1.8)]
        model = MultiOrganCircuitLM(vocab.size, [1024, 1024, 1024], bus_spec, cap_ranges,
                                    seed=a.seed, device=dev, gemm_dtype=gemm_dtype)
        groups = model.param_groups_split(lr_2d=0.02, lr_1d_ratio=0.5)
        for grp in groups:
            grp["base_lr"] = grp["lr"]
        opts = [torch.optim.Adam(groups)]
        total_params = model.trainable_params
        total_nodes = model.total_nodes
    elif a.mode == "4organ_33m":
        # 4 organs x 2048 = 8192 nodes, ~33.6M params (matched to 4096 flat!), BF16 GEMM + FP32 state!
        bus_spec = [
            (0, 1, 256),
            (1, 2, 256),
            (2, 3, 256),
            (0, 2, 128),
            (1, 3, 192),
            (3, 2, 128),
            (2, 1, 128),
            (1, 0, 128),
        ]
        cap_ranges = [(0.003, 0.04), (0.010, 0.15), (0.03, 0.60), (0.08, 2.0)]
        model = MultiOrganCircuitLM(vocab.size, [2048, 2048, 2048, 2048], bus_spec, cap_ranges,
                                    seed=a.seed, device=dev, gemm_dtype=gemm_dtype)
        groups = model.param_groups_split(lr_2d=0.02, lr_1d_ratio=0.5)
        for grp in groups:
            grp["base_lr"] = grp["lr"]
        opts = [torch.optim.Adam(groups)]
        total_params = model.trainable_params
        total_nodes = model.total_nodes
    elif a.mode in ("parallel_2organ", "parallel_2organ_33m"):
        # Parallel Fast + Slow Multi-Organ Cortex (single fused masked GEMM, ZERO serial lag!):
        #   parallel_2organ:     N=2560 (1280+1280, bus=256) -> ~7.81M active links (vs 2048 flat 8.14M)
        #   parallel_2organ_33m: N=5120 (2560+2560, bus=512) -> ~31.3M active links (vs 4096 flat 33.05M)
        is_big = (a.mode == "parallel_2organ_33m")
        if is_big:
            gemm_dtype = torch.bfloat16
        N = 5120 if is_big else 2560
        V = vocab.size
        model = CleanLogCapLM(V, N, seed=a.seed, cap_min=0.002, cap_max=2.0, device=dev, gemm_dtype=gemm_dtype)
        mid = N // 2
        bus_w = 512 if is_big else 256
        mask = torch.zeros(N, N, device=dev, dtype=torch.float32)
        mask[V:N - V, :V] = 1.0
        mask[V:mid, V:mid] = 1.0
        mask[mid:N - V, mid:N - V] = 1.0
        mask[mid:N - V, V:V + bus_w] = 1.0
        mask[V:mid, mid:mid + bus_w] = 1.0
        mask[N - V:, :] = 1.0
        model.gc.mask_up, model.gc.mask_dn = mask, mask.clone()
        g_p = torch.Generator(device=dev).manual_seed(a.seed + 99)
        with torch.no_grad():
            C_t = torch.empty(N, device=dev, dtype=torch.float64)
            C_t[:V] = 0.0025
            u_a = torch.rand(mid - V, generator=g_p, device=dev, dtype=torch.float64)
            C_t[V:mid] = torch.exp(math.log(0.003) + u_a * math.log(0.055 / 0.003))
            u_b = torch.rand(N - V - mid, generator=g_p, device=dev, dtype=torch.float64)
            C_t[mid:N - V] = torch.exp(math.log(0.045) + u_b * math.log(1.8 / 0.045))
            u_o = torch.rand(V, generator=g_p, device=dev, dtype=torch.float64)
            C_t[N - V:] = torch.exp(math.log(0.008) + u_o * math.log(0.025 / 0.008))
            u_n = (torch.log(C_t / 0.002) / model._log_span).clamp(1e-5, 1.0 - 1e-5)
            model.gc.c.copy_(torch.log(u_n / (1.0 - u_n)))
        opt = torch.optim.Adam([
            {"params": [model.gc.w_up, model.gc.w_dn], "lr": 0.02, "base_lr": 0.02},
            {"params": [model.gc.a, model.gc.b, model.gc.c], "lr": 0.01, "base_lr": 0.01},
            {"params": [model.gc.w_bias, model.gc.w_leak, model.in_gain, model.beta], "lr": 0.02, "base_lr": 0.02},
        ])
        opts = [opt]
        total_params = int(2 * mask.sum().item() + 5 * N + 2)
        total_nodes = N
    elif a.mode == "flat_4096_bf16":
        gemm_dtype = torch.bfloat16
        model = CleanLogCapLM(vocab.size, 4096, seed=a.seed, cap_min=0.002, cap_max=2.0, device=dev, gemm_dtype=gemm_dtype)
        opt = torch.optim.Adam([
            {"params": [model.gc.w_up, model.gc.w_dn], "lr": 0.02, "base_lr": 0.02},
            {"params": [model.gc.a, model.gc.b, model.gc.c], "lr": 0.01, "base_lr": 0.01},
            {"params": [model.gc.w_bias, model.gc.w_leak, model.in_gain, model.beta], "lr": 0.02, "base_lr": 0.02},
        ])
        opts = [opt]
        total_params = sum(p.numel() for p in model.parameters())
        total_nodes = 4096
    elif a.mode == "muon_2048":
        model = CleanLogCapLM(vocab.size, 2048, seed=a.seed, cap_min=0.002, cap_max=2.0, device=dev, gemm_dtype=gemm_dtype)
        opt_muon = Muon2D([model.gc.w_up, model.gc.w_dn], lr=a.muon_lr, momentum=0.95)
        for grp in opt_muon.param_groups:
            grp["base_lr"] = grp["lr"]
        opt_adam = torch.optim.Adam([
            {"params": [model.gc.a, model.gc.b, model.gc.c], "lr": 0.01, "base_lr": 0.01},
            {"params": [model.gc.w_bias, model.gc.w_leak, model.in_gain, model.beta], "lr": 0.02, "base_lr": 0.02},
        ])
        opts = [opt_muon, opt_adam]
        total_params = sum(p.numel() for p in model.parameters())
        total_nodes = 2048

    print(f"\n[{name}] mode={a.mode} nodes={total_nodes} params={total_params:,} gemm={gemm_dtype} planned={planned}", flush=True)
    print(f"  init diag: {model.diag_summary()}", flush=True)

    history, recent, update = [], collections.deque(maxlen=50), 0
    seconds = 0.0
    clock = time.perf_counter()

    def tick():
        nonlocal clock, seconds
        now = time.perf_counter()
        seconds += now - clock
        clock = now

    def detach_state(st):
        return [s.detach() for s in st] if isinstance(st, list) else st.detach()

    while update < planned:
        v = model.rest_state(B)
        for x, y in stream_batches(train_ids, B, L):
            mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, update / max(1, planned))))
            for opt in opts:
                for grp in opt.param_groups:
                    grp["lr"] = grp["base_lr"] * mult
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            S = steps[int(pick[update])]
            width = max(1, L * steps[0] // S)
            seen = 0.0
            for xs, ys in zip(x.split(width, dim=1), y.split(width, dim=1)):
                bits, v = model.step_chunk(xs, ys, detach_state(v), S, char_s / S)
                if not torch.isfinite(bits):
                    print(f"FAILED: non-finite loss at update {update}", flush=True)
                    return 1
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                bits.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for opt in opts:
                    opt.step()
                seen += bits.item() * xs.numel()
            update += 1
            recent.append(seen / x.numel())
            if update % 200 == 0 or update == planned:
                tick()
                print(f"  update {update:5d}/{planned}  pass {update/per_pass:4.2f}  train {sum(recent)/len(recent):.3f} bpc  "
                      f"{update*B*L/max(seconds,1e-9):8,.0f} chars/s  {seconds/60:5.1f} min", flush=True)
            if update >= planned or update % per_pass == 0:
                break
        tick()
        held = model.eval_stream(held_ids, dev, steps[-1], char_s / steps[-1])
        diag = model.diag_summary()
        clock = time.perf_counter()
        history.append(dict(passes=update / per_pass, updates=update, train_bits=sum(recent) / len(recent),
                            held_out_bits=held, seconds=seconds, diag=diag))
        print(f"  after {update/per_pass:.2f} passes: held-out {held:.3f} bpc | {diag}", flush=True)

    by_steps = {str(S): model.eval_stream(held_ids, dev, S, char_s / S) for S in (2, 4, 8)}
    step_delta = abs(by_steps["8"] - by_steps["4"])
    allowed = 0.1 * (floor["letter_pairs"] - by_steps["4"])
    sample = model.generate_text(vocab, "Once upon a time", 300, steps_per_char=4, dt=char_s / 4, seed=a.seed)
    out = dict(
        name=name,
        mode=a.mode,
        nodes=total_nodes,
        trainable_params=total_params,
        gemm_dtype=str(gemm_dtype),
        seed=a.seed,
        passes=a.passes,
        floor=floor,
        history=history,
        held_out_by_steps_per_char=by_steps,
        held_out_bits=by_steps["4"],
        held_out_bits_half_step=by_steps["8"],
        step_delta=step_delta,
        step_allowed=allowed,
        step_check_passed=step_delta <= allowed,
        seconds=seconds,
        chars_per_second=update * B * L / max(seconds, 1e-9),
        peak_GB=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None,
        final_diag=model.diag_summary(),
        sample=sample,
    )
    out_path = ROOT / "runs" / f"{name}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if a.save_ckpt:
        ckpt_dir = DATA / "exp_ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(dict(mode=a.mode, model=model.state_dict(), out=out), ckpt_dir / f"{name}.pt")
    print(f"\nDONE {name}: 2/4/8-step = {by_steps['2']:.3f} / {by_steps['4']:.3f} / {by_steps['8']:.3f} bpc "
          f"(delta {step_delta:.3f} <= {allowed:.3f}, pass={out['step_check_passed']}) in {seconds/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
