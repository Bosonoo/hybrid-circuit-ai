"""Gauntlet M1 v2: NMDA Mg2+ Exact-Zero Threshold + Hippocampal Theta-Gamma Phase-Precession Native Memory
(12 December 2026; declared revision in pass_marks_native_memory.txt).

Root-cause diagnosis of M1 v1:
  1. Write-gate sigmoid choke: bias=-5/-6 choked LatchCMOS, HopfieldEngram, and DGMem at init AND never reached
     exact 0.0 during 60 s (3,000 beats), 1 hour (3,600 beats), or 10 mV voltage noise (sigmoid(-6)=0.0025!).
  2. Single-query readout bottleneck: SealTask delivers 8 symbols sequentially (t=0..7) with NO slot-index input
     and demands all 8 symbols in parallel on 1 recall beat. Static-query single-head readouts lacked both an
     internal temporal phase code and parallel multi-probe recall.
  3. HopfieldEngram symmetry collapse: linspace(0, 0.02) initial recency smeared writes 1/K across all slots.

Three physically grounded brain/CMOS fixes (ZERO task-specific hardcoding — learned write switch, learned phase
frequency, learned binding & readout):
  A. NMDA Mg2+ Voltage Block / Memristor Write Threshold: _nmda_gate(z) = ReLU((sigmoid(z) - 0.15) / 0.85).
     Init bias=-0.8 gives smooth gradient on upd 1; below z=-1.735 output is LITERAL 0.000000 -> zero decay over
     60 s, 1 hour, 20 distractors, AND 10 mV thermal voltage noise!
  B. Write-Gated CMOS Theta-Phase Oscillator (hippocampal time cells / theta-gamma phase precession):
     d(phi)/dt = g_write * omega (learned omega, frozen when g_write == 0!). Generates orthogonal harmonic phase
     keys [cos(m*phi), sin(m*phi)] automatically as salient writes arrive!
  C. Multi-Probe Parallel Crossbar Readout (R=8 parallel basis probes read simultaneously in 1 analog cycle) +
     CREB-excitability Straight-Through WTA recruitment for HopfieldEngramV2!

Five M1 v2 circuit-native memory architectures (all ZERO external token buffer):
  - ThetaDeltaCMOS    (Differential memristive Delta-rule crossbar + NMDA + Theta phase + R=8 probes)
  - LatchCMOSV2       (Pure on-node CMOS bistable Schmitt-trigger flip-flops — ZERO memristors! Active noise repair!)
  - HopfieldEngramV2  (Hippocampal engram neurons + CREB-WTA recruitment + NMDA + Theta phase + R=8 probes)
  - DGMemV2           (Dentate-Gyrus sparse granule columns + STRICTLY [0, 1] CMOS memristors + NMDA + R=8 probes)
  - ThetaCascadeCMOS  (Benna-Fusi 3-compartment diffusive RC synaptic cascade + NMDA + Theta phase + R=8 probes)

Usage (from lane_bench/):
  python -I -B -u native_mem_m1_v2.py selftest
  python -I -B -u native_mem_m1_v2.py run --arm ThetaDeltaCMOS --seed 1 --gpu-mem-gb 1.4
  python -I -B -u native_mem_m1_v2.py digest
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import native_mem_m1 as m1  # noqa: E402
import seal  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "native_memory" / "m1_v2"
BEAT_S = m1.BEAT_S


def _nmda_gate(z, dead=0.15):
    """Physical CMOS memristor programming threshold / biological NMDA Mg2+ voltage block:
    smooth gradient when z > -1.735, LITERAL EXACT 0.0 below threshold (zero drift over 1 hour & 10 mV noise!)."""
    return F.relu((torch.sigmoid(z) - dead) / (1.0 - dead))


def _phase_harmonics(phi, n_harm=4):
    """Harmonic theta-phase basis [cos(m*phi), sin(m*phi)] for m=1..n_harm -> (B, 2*n_harm) in [-1, 1]."""
    ms = torch.arange(1, n_harm + 1, device=phi.device, dtype=phi.dtype)
    ang = phi * ms[None, :]  # (B, n_harm)
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)


# ------------------------------------------------------------------------------------ 1. ThetaDeltaCMOS
class ThetaDeltaCMOS(m1.NativeMemCircuitBase):
    """Differential CMOS memristive Delta-rule crossbar + NMDA exact-zero gate + write-gated Theta phase oscillator
    + R=8 parallel analog crossbar readout probes."""

    def __init__(self, n_in, n_out, seed, dev, n_work=36, H=4, Dk=16, Dv=16, R=8, g_max=4.0):
        super().__init__("ThetaDeltaCMOS", n_in, n_out, seed, dev)
        self.n_work, self.H, self.Dk, self.Dv, self.R, self.g_max = n_work, H, Dk, Dv, R, g_max
        self.n_harm = 4
        d_ph = 2 * self.n_harm
        self.core = m1.CMOSCore(n_in, n_work, seed, dev)
        d_src = 2 * n_work + n_in
        # Learned NMDA plasticity switch (starts open enough for crisp gradients; learns exact 0.0 in silence/noise!)
        self.proj_beta = nn.Linear(d_src, H, device=dev)
        with torch.no_grad():
            self.proj_beta.bias.fill_(-0.8)
        # Learned write-gated theta phase frequency omega (starts ~0.785 rad, NOT frozen — fully trainable!)
        self.log_omega = nn.Parameter(torch.tensor(math.log(0.75), device=dev))
        # Keys driven by [src, phase_harmonics]; Values driven by src
        self.proj_k = nn.Linear(d_src + d_ph, H * Dk, device=dev)
        self.proj_u = nn.Linear(d_src, H * Dv, device=dev)
        # R=8 learned parallel readout probe queries (modulated weakly by src so recall gate controls readout)
        self.probe_base = nn.Parameter(torch.randn(R, H, Dk, device=dev) * 0.5)
        self.probe_mod = nn.Linear(d_src, H * Dk, device=dev)
        # Shared per-probe decoder: each of the R=8 analog crossbar probes decodes H*Dv -> 16 through the same synapses!
        self.read_proj = nn.Linear(H * Dv, 16, device=dev)
        self.readout = m1.CMOSReadout(2 * n_work + R * 16, n_out, seed, dev)

    def prepare(self):
        self.P = self.core.physical()

    def start(self, B):
        dev = self.proj_beta.bias.device
        return dict(
            v=torch.full((B, self.n_work), 0.5, device=dev),
            phi=torch.zeros(B, 1, device=dev),
            M=torch.zeros(B, self.H, self.Dv, self.Dk, device=dev),
            r_mem=torch.full((B, 128), 0.5, device=dev),
        )

    def beat(self, st, x, n_sub, dt_override=None):
        v, phi, M = st["v"], st["phi"], st["M"]
        dt = (dt_override if dt_override is not None else BEAT_S) / n_sub
        B = v.shape[0]
        for _ in range(n_sub):
            v = self.core.step_one(v, x, dt, self.P)
        src = torch.cat([self.core.gates(v), x], dim=-1)
        beta_h = _nmda_gate(self.proj_beta(src))                         # (B, H) exact 0 below threshold!
        g_write = beta_h.mean(dim=-1, keepdim=True)                      # (B, 1)
        ph_vec = _phase_harmonics(phi, self.n_harm)                      # (B, 8)
        k = m1._norm_divisive(self.proj_k(torch.cat([src, ph_vec], -1)).view(B, self.H, self.Dk))
        u = torch.tanh(self.proj_u(src).view(B, self.H, self.Dv))

        # Differential memristor update: W_eff = ReLU(M) - ReLU(-M)
        W_eff = F.relu(M) - F.relu(-M)
        pred = torch.einsum("bhvk,bhk->bhv", W_eff, k)
        M = (W_eff + beta_h[:, :, None, None] * torch.einsum("bhv,bhk->bhvk", u - pred, k)).clamp(-self.g_max, self.g_max)
        # Advance theta phase ONLY when NMDA write gate fires!
        omega = self.log_omega.exp().clamp(0.1, 3.14)
        phi = phi + g_write * omega

        # Parallel R-probe analog crossbar readout
        q_mod = self.probe_mod(src).view(B, 1, self.H, self.Dk)
        q_all = m1._norm_divisive(self.probe_base[None, :, :, :] + 0.25 * q_mod)  # (B, R, H, Dk)
        W_rd = F.relu(M) - F.relu(-M)
        r_all = torch.einsum("bhvk,brhk->brhv", W_rd, q_all).reshape(B, self.R, self.H * self.Dv)
        r_mem = torch.sigmoid(self.read_proj(r_all)).reshape(B, -1)
        v = self._inject_noise(v)
        return dict(v=v, phi=phi, M=M, r_mem=r_mem)

    def out(self, st):
        return self.readout(torch.cat([self.core.gates(st["v"]), st["r_mem"]], dim=-1))


# ------------------------------------------------------------------------------------ 2. LatchCMOSV2 (Pure On-Node Bistable Flip-Flops)
class LatchCMOSV2(m1.NativeMemCircuitBase):
    """Pure on-node CMOS Cross-Coupled Schmitt-Trigger Bistable Flip-Flop Bank (ZERO memristors!).
    Fixes M1 v1: NMDA exact-zero write switch (init -0.8), stable 0V basin init, write-gated Theta phase demux!
    Actively snaps +/-10 mV noise on EVERY latch node back to {0.000, 1.000} V on every beat!"""

    def __init__(self, n_in, n_out, seed, dev, n_work=36, n_latch=64):
        super().__init__("LatchCMOSV2", n_in, n_out, seed, dev)
        self.n_work, self.n_latch, self.n_harm = n_work, n_latch, 4
        d_ph = 2 * self.n_harm
        self.core = m1.CMOSCore(n_in, n_work, seed, dev)
        d_src = 2 * n_work + n_in
        d_ctrl = d_src + d_ph
        g = torch.Generator(device=dev).manual_seed(seed + 19)
        # Global NMDA write enable + per-latch phase-routed write switch
        self.proj_gw = nn.Linear(d_src, 1, device=dev)
        with torch.no_grad():
            self.proj_gw.bias.fill_(-0.8)
        self.log_omega = nn.Parameter(torch.tensor(math.log(0.75), device=dev))
        self.sw_route = nn.Linear(d_ctrl, n_latch, device=dev)
        with torch.no_grad():
            self.sw_route.bias.fill_(0.0)
        # Pull-up / pull-down write conductances per latch (non-negative CMOS!)
        p0 = min(max(1.0 / (0.3 * d_ctrl), 1e-4), 0.3)
        self.lat_wu = nn.Parameter(torch.full((n_latch, d_ctrl), _logit(p0), device=dev) + 0.5 * torch.randn(n_latch, d_ctrl, generator=g, device=dev))
        self.lat_wd = nn.Parameter(torch.full((n_latch, d_ctrl), _logit(p0), device=dev) + 0.5 * torch.randn(n_latch, d_ctrl, generator=g, device=dev))
        self.log_g_lat = nn.Parameter(torch.tensor(math.log(2.5), device=dev))
        self.log_g_w = nn.Parameter(torch.tensor(math.log(25.0), device=dev))
        self.c_lat = 0.012
        self.readout = m1.CMOSReadout(2 * n_work + n_latch, n_out, seed, dev)

    def prepare(self):
        self.P = self.core.physical()

    def start(self, B):
        dev = self.proj_gw.bias.device
        return dict(
            v=torch.full((B, self.n_work), 0.5, device=dev),
            phi=torch.zeros(B, 1, device=dev),
            v_lat=torch.zeros(B, self.n_latch, device=dev),  # stable 0V basin (NOT unstable 0.5V saddle!)
        )

    def beat(self, st, x, n_sub, dt_override=None):
        v, phi, v_lat = st["v"], st["phi"], st["v_lat"]
        dt = (dt_override if dt_override is not None else BEAT_S) / n_sub
        g_lat = self.log_g_lat.exp().clamp(1.0, 12.0)
        g_w = self.log_g_w.exp().clamp(8.0, 80.0)
        Wu = torch.sigmoid(self.lat_wu)
        Wd = torch.sigmoid(self.lat_wd)

        # Compute NMDA write gate & phase routing once per beat from working core
        for _ in range(n_sub):
            v = self.core.step_one(v, x, dt, self.P)
        src = torch.cat([self.core.gates(v), x], dim=-1)
        gw_global = _nmda_gate(self.proj_gw(src))                        # (B, 1) exact 0 below threshold!
        ph_vec = _phase_harmonics(phi, self.n_harm)
        ctrl = torch.cat([src, ph_vec], dim=-1)
        sw = gw_global * torch.sigmoid(self.sw_route(ctrl))              # (B, n_latch) exact 0 when gw_global == 0!
        w_up_drive = g_w * sw * (ctrl @ Wu.T) / max(1.0, ctrl.shape[-1] * 0.1)
        w_dn_drive = g_w * sw * (ctrl @ Wd.T) / max(1.0, ctrl.shape[-1] * 0.1)

        # Step bistable CMOS Schmitt-trigger flip-flops (exact exponential update; snaps to {0, 1} V when sw == 0!)
        for _ in range(n_sub):
            fb_up = g_lat * torch.sigmoid(18.0 * (v_lat - 0.5))
            fb_dn = g_lat * torch.sigmoid(-18.0 * (v_lat - 0.5))
            up = fb_up + w_up_drive
            dn = fb_dn + w_dn_drive
            tot = (up + dn).clamp_min(1e-8)
            x_exp = -tot * (dt / self.c_lat)
            a = torch.exp(x_exp)
            b = (-torch.expm1(x_exp)) * (up / tot)
            v_lat = (a * v_lat + b).clamp(0.0, 1.0)

        omega = self.log_omega.exp().clamp(0.1, 3.14)
        phi = phi + gw_global * omega
        # Inject voltage noise on BOTH working AND ALL 64 latch nodes (latches actively error-correct it!)
        v = self._inject_noise(v)
        v_lat = self._inject_noise(v_lat)
        return dict(v=v, phi=phi, v_lat=v_lat)

    def out(self, st):
        return self.readout(torch.cat([self.core.gates(st["v"]), st["v_lat"]], dim=-1))


# ------------------------------------------------------------------------------------ 3. HopfieldEngramV2
class HopfieldEngramV2(m1.NativeMemCircuitBase):
    """Hippocampal Modern-Hopfield Engram Neurons v2:
    Fixes M1 v1: NMDA exact-zero gate, CREB-excitability Straight-Through WTA recruitment (zero symmetry collapse!),
    Theta-phase temporal keys, null_logit=0.0, and R=8 parallel Hopfield readout probes!"""

    def __init__(self, n_in, n_out, seed, dev, n_work=36, K_eng=16, Dk=16, Dv=16, R=8):
        super().__init__("HopfieldEngramV2", n_in, n_out, seed, dev)
        self.n_work, self.K_eng, self.Dk, self.Dv, self.R, self.n_harm = n_work, K_eng, Dk, Dv, R, 4
        d_ph = 2 * self.n_harm
        self.core = m1.CMOSCore(n_in, n_work, seed, dev)
        d_src = 2 * n_work + n_in
        self.proj_gw = nn.Linear(d_src, 1, device=dev)
        with torch.no_grad():
            self.proj_gw.bias.fill_(-0.8)
        self.log_omega = nn.Parameter(torch.tensor(math.log(0.75), device=dev))
        self.proj_k = nn.Linear(d_src + d_ph, Dk, device=dev)
        self.proj_u = nn.Linear(d_src, Dv, device=dev)
        self.probe_base = nn.Parameter(torch.randn(R, Dk, device=dev) * 0.5)
        self.probe_mod = nn.Linear(d_src, Dk, device=dev)
        self.log_bq = nn.Parameter(torch.tensor(math.log(10.0), device=dev))
        self.match_thr = nn.Parameter(torch.tensor(0.82, device=dev))
        self.null_logit = nn.Parameter(torch.tensor(0.0, device=dev))
        self.readout = m1.CMOSReadout(2 * n_work + R * Dv, n_out, seed, dev)

    def prepare(self):
        self.P = self.core.physical()

    def start(self, B):
        dev = self.proj_gw.bias.device
        r_init = torch.linspace(0.0, 1.0, self.K_eng, device=dev)[None, :].expand(B, -1).clone()
        return dict(
            v=torch.full((B, self.n_work), 0.5, device=dev),
            phi=torch.zeros(B, 1, device=dev),
            K=torch.zeros(B, self.K_eng, self.Dk, device=dev),
            V=torch.full((B, self.K_eng, self.Dv), 0.5, device=dev),
            occ=torch.zeros(B, self.K_eng, device=dev),
            rec=r_init,
            r_mem=torch.full((B, self.R * self.Dv), 0.5, device=dev),
        )

    def beat(self, st, x, n_sub, dt_override=None):
        v, phi, K, V, occ, rec = st["v"], st["phi"], st["K"], st["V"], st["occ"], st["rec"]
        dt = (dt_override if dt_override is not None else BEAT_S) / n_sub
        B = v.shape[0]
        for _ in range(n_sub):
            v = self.core.step_one(v, x, dt, self.P)
        src = torch.cat([self.core.gates(v), x], dim=-1)
        g_w = _nmda_gate(self.proj_gw(src))                              # (B, 1) exact 0 below threshold!
        ph_vec = _phase_harmonics(phi, self.n_harm)
        k = m1._norm_divisive(self.proj_k(torch.cat([src, ph_vec], -1))) # (B, Dk)
        u = torch.sigmoid(self.proj_u(src))                              # (B, Dv)

        # CREB-excitability Straight-Through WTA recruitment vs in-place reconsolidation
        sim_w = torch.einsum("bd,bmd->bm", k, K)
        occ_sim = sim_w * occ - 10.0 * (1.0 - occ)
        max_sim = occ_sim.max(dim=-1, keepdim=True).values
        is_recon = torch.sigmoid(20.0 * (max_sim - self.match_thr))
        p_recon = torch.softmax(20.0 * occ_sim, dim=-1)
        score_free = -10.0 * occ - 2.0 * rec
        p_free_soft = torch.softmax(12.0 * score_free, dim=-1)
        p_free_hard = F.one_hot(score_free.argmax(dim=-1), self.K_eng).to(score_free.dtype)
        p_free = p_free_hard + (p_free_soft - p_free_soft.detach())
        p_w = is_recon * p_recon + (1.0 - is_recon) * p_free
        alpha = g_w * p_w                                                # (B, K_eng), exact 0 when g_w == 0!

        K_new = (1.0 - alpha[:, :, None]) * K + alpha[:, :, None] * k[:, None, :]
        K_new = torch.where((occ + alpha)[:, :, None] > 1e-4, m1._norm_divisive(K_new), K_new)
        V_new = (1.0 - alpha[:, :, None]) * V + alpha[:, :, None] * u[:, None, :]
        occ_new = 1.0 - (1.0 - occ) * (1.0 - alpha)
        rec_new = rec * (1.0 - 0.05 * g_w) + alpha

        omega = self.log_omega.exp().clamp(0.1, 3.14)
        phi = phi + g_w * omega

        # Parallel R=8 Hopfield probes!
        bq = self.log_bq.exp().clamp(2.0, 40.0)
        q_all = m1._norm_divisive(self.probe_base[None, :, :] + 0.25 * self.probe_mod(src)[:, None, :])  # (B, R, Dk)
        sim_q = bq * torch.einsum("brd,bmd->brm", q_all, K_new) + torch.log(occ_new.clamp_min(1e-6))[:, None, :]
        logits_q = torch.cat([self.null_logit.expand(B, self.R, 1), sim_q], dim=-1)
        attn = torch.softmax(logits_q, dim=-1)
        v_read = torch.einsum("brm,bmd->brd", attn[:, :, 1:], V_new) + attn[:, :, :1] * 0.5
        r_mem = v_read.reshape(B, -1)
        v = self._inject_noise(v)
        return dict(v=v, phi=phi, K=K_new, V=V_new, occ=occ_new, rec=rec_new, r_mem=r_mem)

    def out(self, st):
        return self.readout(torch.cat([self.core.gates(st["v"]), st["r_mem"]], dim=-1))


# ------------------------------------------------------------------------------------ 4. DGMemV2 (Strictly [0,1] Memristors)
class DGMemV2(m1.NativeMemCircuitBase):
    """Dentate-Gyrus Sparse Lateral-Inhibition Granule Columns + STRICTLY NON-NEGATIVE [0, 1] CMOS Memristors!
    Exact RC relaxation write & voltage-divider read; NMDA exact-zero gate + Theta phase + R=8 parallel probes."""

    def __init__(self, n_in, n_out, seed, dev, n_work=36, K_col=32, Dv=16, R=8):
        super().__init__("DGMemV2", n_in, n_out, seed, dev)
        self.n_work, self.K_col, self.Dv, self.R, self.n_harm = n_work, K_col, Dv, R, 4
        d_ph = 2 * self.n_harm
        self.core = m1.CMOSCore(n_in, n_work, seed, dev)
        d_src = 2 * n_work + n_in
        self.proj_gw = nn.Linear(d_src, 1, device=dev)
        with torch.no_grad():
            self.proj_gw.bias.fill_(-0.8)
        self.log_omega = nn.Parameter(torch.tensor(math.log(0.75), device=dev))
        self.dg_k = nn.Linear(d_src + d_ph, K_col, device=dev)
        self.proj_u = nn.Linear(d_src, Dv, device=dev)
        self.probe_q = nn.Parameter(torch.randn(R, K_col, device=dev) * 0.5)
        self.log_temp = nn.Parameter(torch.tensor(math.log(10.0), device=dev))
        self.log_rate = nn.Parameter(torch.tensor(math.log(12.0), device=dev))
        self.readout = m1.CMOSReadout(2 * n_work + R * Dv, n_out, seed, dev)

    def prepare(self):
        self.P = self.core.physical()

    def start(self, B):
        dev = self.proj_gw.bias.device
        return dict(
            v=torch.full((B, self.n_work), 0.5, device=dev),
            phi=torch.zeros(B, 1, device=dev),
            M_up=torch.zeros(B, self.Dv, self.K_col, device=dev),
            M_dn=torch.zeros(B, self.Dv, self.K_col, device=dev),
            r_mem=torch.full((B, self.R * self.Dv), 0.5, device=dev),
        )

    def beat(self, st, x, n_sub, dt_override=None):
        v, phi, M_up, M_dn = st["v"], st["phi"], st["M_up"], st["M_dn"]
        dt = (dt_override if dt_override is not None else BEAT_S) / n_sub
        B = v.shape[0]
        for _ in range(n_sub):
            v = self.core.step_one(v, x, dt, self.P)
        src = torch.cat([self.core.gates(v), x], dim=-1)
        g_w = _nmda_gate(self.proj_gw(src))                              # (B, 1) exact 0 below threshold!
        ph_vec = _phase_harmonics(phi, self.n_harm)
        temp = self.log_temp.exp().clamp(2.0, 35.0)
        rate = self.log_rate.exp().clamp(1.0, 40.0)
        a_w = torch.softmax(temp * self.dg_k(torch.cat([src, ph_vec], -1)), dim=-1)  # (B, K_col)
        u = torch.sigmoid(self.proj_u(src))
        alpha = (-torch.expm1(-rate * g_w * a_w))[:, None, :]            # exact 0 when g_w == 0!
        M_up = (1.0 - alpha) * M_up + alpha * u[:, :, None]
        M_dn = (1.0 - alpha) * M_dn + alpha * (1.0 - u[:, :, None])
        omega = self.log_omega.exp().clamp(0.1, 3.14)
        phi = phi + g_w * omega

        # Parallel R=8 CMOS voltage-divider reads!
        a_r = torch.softmax(temp * self.probe_q, dim=-1)                 # (R, K_col)
        g_up = torch.einsum("bvk,rk->brv", M_up, a_r)
        g_dn = torch.einsum("bvk,rk->brv", M_dn, a_r)
        g0 = 0.05
        v_read = (g_up + 0.5 * g0) / (g_up + g_dn + g0)
        r_mem = v_read.reshape(B, -1)
        v = self._inject_noise(v)
        return dict(v=v, phi=phi, M_up=M_up, M_dn=M_dn, r_mem=r_mem)

    def out(self, st):
        return self.readout(torch.cat([self.core.gates(st["v"]), st["r_mem"]], dim=-1))


# ------------------------------------------------------------------------------------ 5. ThetaCascadeCMOS
class ThetaCascadeCMOS(ThetaDeltaCMOS):
    """Benna-Fusi 3-Compartment Diffusive RC Synaptic Cascade (W1 <-> W2 <-> W3) + NMDA + Theta phase + R=8 probes!"""

    def __init__(self, n_in, n_out, seed, dev, n_work=36, H=4, Dk=16, Dv=16, R=8, g_max=4.0):
        super().__init__(n_in, n_out, seed, dev, n_work=n_work, H=H, Dk=Dk, Dv=Dv, R=R, g_max=g_max)
        self.arm = "ThetaCascadeCMOS"
        self.w_diff = nn.Parameter(torch.tensor([-2.0, -3.5], device=dev))
        self.mix_logits = nn.Parameter(torch.tensor([0.5, 0.5, 1.0], device=dev))

    def start(self, B):
        dev = self.proj_beta.bias.device
        z = torch.zeros(B, self.H, self.Dv, self.Dk, device=dev)
        return dict(
            v=torch.full((B, self.n_work), 0.5, device=dev),
            phi=torch.zeros(B, 1, device=dev),
            W1=z.clone(), W2=z.clone(), W3=z.clone(),
            r_mem=torch.full((B, 128), 0.5, device=dev),
        )

    def beat(self, st, x, n_sub, dt_override=None):
        v, phi, W1, W2, W3 = st["v"], st["phi"], st["W1"], st["W2"], st["W3"]
        dt_beat = dt_override if dt_override is not None else BEAT_S
        dt = dt_beat / n_sub
        B = v.shape[0]
        for _ in range(n_sub):
            v = self.core.step_one(v, x, dt, self.P)
        src = torch.cat([self.core.gates(v), x], dim=-1)
        beta_h = _nmda_gate(self.proj_beta(src))
        g_write = beta_h.mean(dim=-1, keepdim=True)
        ph_vec = _phase_harmonics(phi, self.n_harm)
        k = m1._norm_divisive(self.proj_k(torch.cat([src, ph_vec], -1)).view(B, self.H, self.Dk))
        u = torch.tanh(self.proj_u(src).view(B, self.H, self.Dv))
        pred = torch.einsum("bhvk,bhk->bhv", W1, k)
        W1 = (W1 + beta_h[:, :, None, None] * torch.einsum("bhv,bhk->bhvk", u - pred, k)).clamp(-self.g_max, self.g_max)
        # Passive charge-conserving RC equilibration between compartments (zero leak to ground -> holds forever!)
        g12 = torch.sigmoid(self.w_diff[0]) * 0.4
        g23 = torch.sigmoid(self.w_diff[1]) * 0.2
        s12 = 1.0 - torch.exp(-g12 * (dt_beat / BEAT_S))
        s23 = 1.0 - torch.exp(-g23 * (dt_beat / BEAT_S))
        eq12 = (W1 + 4.0 * W2) / 5.0; W1 = W1 + s12 * (eq12 - W1); W2 = W2 + s12 * (eq12 - W2)
        eq23 = (W2 + 4.0 * W3) / 5.0; W2 = W2 + s23 * (eq23 - W2); W3 = W3 + s23 * (eq23 - W3)
        omega = self.log_omega.exp().clamp(0.1, 3.14)
        phi = phi + g_write * omega

        mix = torch.softmax(self.mix_logits, dim=0)
        W_rd = mix[0] * W1 + mix[1] * W2 + mix[2] * W3
        q_mod = self.probe_mod(src).view(B, 1, self.H, self.Dk)
        q_all = m1._norm_divisive(self.probe_base[None, :, :, :] + 0.25 * q_mod)
        r_all = torch.einsum("bhvk,brhk->brhv", W_rd, q_all).reshape(B, self.R, self.H * self.Dv)
        r_mem = torch.sigmoid(self.read_proj(r_all)).reshape(B, -1)
        v = self._inject_noise(v)
        return dict(v=v, phi=phi, W1=W1, W2=W2, W3=W3, r_mem=r_mem)


ARMS = dict(
    ThetaDeltaCMOS=ThetaDeltaCMOS,
    LatchCMOSV2=LatchCMOSV2,
    HopfieldEngramV2=HopfieldEngramV2,
    DGMemV2=DGMemV2,
    ThetaCascadeCMOS=ThetaCascadeCMOS,
)


def run_m1_v2(arm, seed, dev, updates=2000, batch=128, lr0=5e-3):
    task = seal.SealTask(dev)
    net = ARMS[arm](task.n_in, task.n_out, seed, dev).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    gen = torch.Generator(device=dev).manual_seed(1100 + seed)
    n_par = net.trainable_count()
    print(f"[M1-v2 {arm} s{seed}] trainable={n_par:,}  updates={updates}  dev={dev}", flush=True)
    t0 = time.perf_counter()
    stages = (10, 25, 50, 100)
    stg, stg_u, log = 0, 0, []

    for u in range(updates):
        gap = stages[stg]
        frac = u / max(1, updates)
        lr = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        s, x = task.batch(batch, gen, gap, distractor_p=seal.DIST_P, half_distractors=True)
        net.prepare()
        st = net.start(batch)
        for t in range(x.shape[1]):
            st = net.beat(st, x[:, t], 2)
        lg = net.out(st).view(batch, task.L, seal.K)
        loss = F.cross_entropy(lg.reshape(-1, seal.K), s.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        stg_u += 1

        if (u + 1) % 100 == 0 or u + 1 == updates:
            r = m1.eval_m1_point(net, task, gap, n=256, n_distractors=max(2, gap // 5), chunk=256)
            log.append(dict(upd=u + 1, stage=stg, gap=gap, loss=round(float(loss.detach()), 4), **r))
            print(f"  upd {u+1:4d}/{updates} stg={stg}(gap={gap:3d}) loss={float(loss.detach()):.4f} "
                  f"bits={r['bits']:5.2f}/32 sym={r['sym_acc_pct']:5.1f}% ({time.perf_counter()-t0:.0f}s)", flush=True)
            if stg < len(stages) - 1 and (r["bits"] >= 30.5 or stg_u >= 400):
                stg += 1
                stg_u = 0

    print(f"[M1-v2 {arm} s{seed}] Evaluating T0, T1(10s), T2(60s), T_1hr(3600s), T3(dist20), T4(noise)...", flush=True)
    res = dict(
        arm=arm, seed=seed, trainable=n_par, updates=updates, seconds=round(time.perf_counter() - t0, 1),
        T0_02s=m1.eval_m1_point(net, task, 10, n=1024),
        T1_10s=m1.eval_m1_point(net, task, 500, n=1024),
        T2_60s=m1.eval_m1_point(net, task, 3000, n=1024),
        T_1hr=m1.eval_m1_point(net, task, 3600, n=1024, dt_override=1.0, seed_off=77),
        T3_dist20=m1.eval_m1_point(net, task, 100, n=1024, n_distractors=20),
        T4_noise=m1.eval_m1_point(net, task, 250, n=1024, noise=0.01),
        log=log,
    )
    marks = dict(
        NM1_V=res["T0_02s"]["bits"] >= 28.0,
        NM1_10s=res["T1_10s"]["bits"] >= 28.0,
        NM1_60s=res["T2_60s"]["bits"] >= 28.0,
        NM1_1hr=res["T_1hr"]["bits"] >= 25.0,
        NM1_dist=res["T3_dist20"]["bits"] >= 28.0,
        NM1_noise=res["T4_noise"]["bits"] >= 28.0,
    )
    res["marks"] = marks
    res["all_pass"] = all(marks.values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"m1v2_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[M1-v2 {arm} s{seed} RESULT] T0={res['T0_02s']['bits']:5.2f}  T1(10s)={res['T1_10s']['bits']:5.2f}  "
          f"T2(60s)={res['T2_60s']['bits']:5.2f}  T_1hr={res['T_1hr']['bits']:5.2f}  "
          f"T3(d20)={res['T3_dist20']['bits']:5.2f}  T4(noi)={res['T4_noise']['bits']:5.2f}  "
          f"PASS={sum(marks.values())}/6", flush=True)
    return res


def selftest(dev):
    print("=== native_mem_m1_v2.py selftest ===", flush=True)
    task = seal.SealTask(dev)
    for arm in ARMS:
        net = ARMS[arm](task.n_in, task.n_out, 1, dev).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        gen = torch.Generator(device=dev).manual_seed(1)
        s, x = task.batch(8, gen, 10, distractor_p=0.2)
        net.prepare()
        st = net.start(8)
        for t in range(x.shape[1]):
            st = net.beat(st, x[:, t], 2)
        lg = net.out(st).view(8, task.L, seal.K)
        loss = F.cross_entropy(lg.reshape(-1, seal.K), s.reshape(-1))
        assert torch.isfinite(loss), f"{arm} non-finite"
        opt.zero_grad(); loss.backward(); opt.step()
        # Check exact NMDA zero below threshold
        assert float(_nmda_gate(torch.tensor(-3.0))) == 0.0
        with torch.no_grad():
            st2 = net.beat(st, torch.zeros_like(x[:, 0]), 2, dt_override=1.0)
            assert torch.isfinite(net.out(st2)).all()
        print(f"  {arm:17s}: trainable={net.trainable_count():6,d}  loss={float(loss.detach()):.4f}  ok", flush=True)
    print("ALL PASS", flush=True)


def digest():
    print("=== GAUNTLET M1-v2 DIGEST (seal.py Load-8 = 32 bits) ===")
    print("  REF arm2 (prior best circuit):  T0=11.10  10s= 2.94  60s= 0.25  1hr=  —    d20=10.62  noi= 1.29")
    print("  REF armG (keep-GRU ceiling):    T0=31.95  10s=30.78  60s= 8.64  1hr=  —    d20=31.97  noi=23.77")
    for arm in ARMS:
        for s in (1, 2, 3):
            p = OUT / f"m1v2_{arm}_s{s}.json"
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                m = r["marks"]
                print(f"  {arm:17s} s{s} ({r['trainable']:6,d}p): "
                      f"T0={r['T0_02s']['bits']:5.2f}  10s={r['T1_10s']['bits']:5.2f}  "
                      f"60s={r['T2_60s']['bits']:5.2f}  1hr={r['T_1hr']['bits']:5.2f}  "
                      f"d20={r['T3_dist20']['bits']:5.2f}  noi={r['T4_noise']['bits']:5.2f}  "
                      f"[{sum(m.values())}/6 {'ALL PASS' if r['all_pass'] else 'FAIL'}] ({r['seconds']}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run", "digest"])
    ap.add_argument("--arm", choices=list(ARMS), default="ThetaDeltaCMOS")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--gpu-mem-gb", type=float, default=1.4)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        selftest(dev)
    elif o.cmd == "digest":
        digest()
    else:
        run_m1_v2(o.arm, o.seed, dev, updates=o.updates)


if __name__ == "__main__":
    main()
