"""Tightening Run 3: 3-Stage Gated Harmonic Resonator Bank + Quadrature Envelopes.

Changes from Run 2 (grow/run2_holding.py):
  - Replaces passive RC low-pass filter bank (which cannot form narrow bands or reject 50/60 Hz
    and midpoints) with 4 channels of 3-stage gated harmonic resonators (pure rail-gated links,
    100% model/circuit.py primitives, zero node-to-node plain links) + quadrature envelopes.
  - Tone set refined to [13, 25, 38, 76] Hz (top tone 76 Hz for tight dt=1ms parity; wide 29 Hz
    notch around 50 & 60 Hz; >= 1 full cycle even at 80 ms).
  - Hard-off write gates (a=+24, b=-16 -> G_off ~ 1e-7) with 2 parallel links on M1 and 3 on M2
    so holding drift stays at W1's native 0.66%/0.57% while active step hits 4-8% of range.
  - Training batch includes explicit off-band rejection tones (midpoints, 50/60 Hz, 2*f_top).

Usage:
    python grow/run3_resonators.py --seed 42
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GROW_DIR = Path(__file__).resolve().parent
CIRCUIT_ROOT = GROW_DIR.parent
if str(CIRCUIT_ROOT) not in sys.path:
    sys.path.insert(0, str(CIRCUIT_ROOT))

from model.circuit import FIXED, G_MAX, GATED, K_MAX, LEARNED, V_S, Circuit, Topology  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.waves import initial_states  # noqa: E402

TONE_FREQS = {
    "00": 13.0,   # line 1 down (dimmer)
    "01": 25.0,   # line 1 up   (brighter)
    "10": 38.0,   # line 2 down (slower)
    "11": 76.0,   # line 2 up   (faster)
}
CMD_LIST = ("00", "01", "10", "11")
OFF_BAND_FREQS = (19.0, 31.5, 50.0, 57.0, 60.0, 152.0)
N_STAGES = 3
W1_NPZ = CIRCUIT_ROOT / "runs" / "w1_final.npz"


class GrownCircuit(Circuit):
    def __init__(self, topo: Topology):
        super().__init__(topo)
        self.IN = topo.roles["IN"]

    def injected(self, p, u):
        I = np.zeros(u.shape[:-1] + (self.topo.n,))
        k = self.input_gain(p)
        I[..., self.W] = k[0] * u[..., 0]
        I[..., self.D] = k[1] * u[..., 1]
        if u.shape[-1] >= 3:
            I[..., self.IN] = k[2] * u[..., 2]
        return I


def build_grown_topology() -> Topology:
    base = build_wave_topology()
    n_base, e_base = base.n, base.E

    new_names = ["IN", "E_IN"]
    for k in range(4):
        for st in range(1, N_STAGES + 1):
            new_names += [f"X{st}_{k}", f"Y{st}_{k}"]
        new_names += [f"E{k}", f"H{k}"]

    names = list(base.names) + new_names
    ix = {nm: i for i, nm in enumerate(names)}
    n = len(names)
    SRC, GND = n, n + 1

    rows, tags = [], []
    for e in range(e_base):
        i, j = int(base.edges[e, 0]), int(base.edges[e, 1])
        i = SRC if i == base.src else (GND if i == base.gnd else i)
        j = SRC if j == base.src else (GND if j == base.gnd else j)
        rows.append((i, j, int(base.kind[e]), int(base.gate[e]), float(base.fixed_g[e])))
        tags.append(f"core_{base.tags[e]}")

    def add(i, j, kind=LEARNED, gate=-1, fixed_g=0.0, tag=""):
        rows.append((i, j, kind, gate, fixed_g))
        tags.append(tag)

    IN, E_IN = ix["IN"], ix["E_IN"]
    # Input node biased cleanly at 0.50 V + broadband full-wave envelope E_IN
    add(SRC, IN, FIXED, fixed_g=1.0, tag="in_bias_up")
    add(IN, GND, FIXED, fixed_g=1.0, tag="in_bias_dn")
    add(SRC, E_IN, GATED, IN, tag="ein_up_p")
    add(SRC, E_IN, GATED, IN, tag="ein_up_m")
    add(E_IN, GND, LEARNED, tag="ein_leak")

    # 4 channels x 3-stage passive-damped gated harmonic resonators + quadrature full-wave envelope E_k
    for k in range(4):
        for st in range(1, N_STAGES + 1):
            x, y = ix[f"X{st}_{k}"], ix[f"Y{st}_{k}"]
            drv = IN if st == 1 else ix[f"Y{st - 1}_{k}"]
            add(SRC, x, GATED, drv, tag=f"s{st}_in_u_{k}")
            add(x, GND, GATED, drv, tag=f"s{st}_in_d_{k}")
            add(SRC, x, GATED, y, tag=f"s{st}_fbx_u_{k}")
            add(x, GND, GATED, y, tag=f"s{st}_fbx_d_{k}")
            add(SRC, y, GATED, x, tag=f"s{st}_fby_u_{k}")
            add(y, GND, GATED, x, tag=f"s{st}_fby_d_{k}")
        ek = ix[f"E{k}"]
        xf, yf = ix[f"X{N_STAGES}_{k}"], ix[f"Y{N_STAGES}_{k}"]
        # Quadrature full-wave rectification of (X3, Y3) -> ripple-free phase-invariant DC envelope!
        add(SRC, ek, GATED, xf, tag=f"e_xp_{k}")
        add(SRC, ek, GATED, xf, tag=f"e_xm_{k}")
        add(SRC, ek, GATED, yf, tag=f"e_yp_{k}")
        add(SRC, ek, GATED, yf, tag=f"e_ym_{k}")
        add(ek, GND, LEARNED, tag=f"e_leak_{k}")

    # Decision nodes H0..H3: excited by own resonator E_k, inhibited by OTHER E_m AND broadband E_IN (ratio competition!)
    for j in range(4):
        hj = ix[f"H{j}"]
        add(hj, GND, LEARNED, tag=f"h_leak_{j}")
        add(SRC, hj, GATED, ix[f"E{j}"], tag=f"h_exc_own_{j}")
        # Ratio competition against E_IN (helps suppress off-band tones & loudness swings!)
        add(hj, GND, GATED, E_IN, tag=f"h_inh_ein_{j}")
        for m in range(4):
            if m != j:
                add(hj, GND, GATED, ix[f"E{m}"], tag=f"h_inh_e_{j}_{m}")
                add(hj, GND, GATED, ix[f"H{m}"], tag=f"h_lat_{j}_{m}")

    # Closed-at-birth hard-off write gates directly onto frozen W1 (M1: 2 parallel, M2: 3 parallel)
    write_edges = []
    for j, (target_nm, rail, n_par, tag_s) in enumerate((
        ("M1", GND, 2, "wr_m1_dn"),
        ("M1", SRC, 2, "wr_m1_up"),
        ("M2", GND, 3, "wr_m2_dn"),
        ("M2", SRC, 3, "wr_m2_up"),
    )):
        hj = ix[f"H{j}"]
        for rep in range(n_par):
            write_edges.append(len(rows))
            if rail == SRC:
                add(SRC, ix[target_nm], GATED, hj, tag=f"{tag_s}_r{rep}")
            else:
                add(ix[target_nm], GND, GATED, hj, tag=f"{tag_s}_r{rep}")

    cap_min = np.full(n, 0.0005)
    cap_min[:n_base] = np.broadcast_to(base.cap_min, (n_base,))
    cap_min[IN] = 0.0003
    cap_min[E_IN] = 0.005
    for k in range(4):
        for st in range(1, N_STAGES + 1):
            cap_min[ix[f"X{st}_{k}"]] = 0.0005
            cap_min[ix[f"Y{st}_{k}"]] = 0.0005
        cap_min[ix[f"E{k}"]] = 0.004
        cap_min[ix[f"H{k}"]] = 0.005

    roles = dict(base.roles)
    roles.update(
        IN=IN,
        E_IN=E_IN,
        res_nodes=[ix[f"{p}{st}_{k}"] for k in range(4) for st in range(1, N_STAGES + 1) for p in ("X", "Y")],
        E=[ix[f"E{k}"] for k in range(4)],
        H_grow=[ix[f"H{k}"] for k in range(4)],
        n_base=n_base,
        e_base=e_base,
        write_edges=write_edges,
    )
    topo = Topology(
        names=names,
        edges=np.array([[r[0], r[1]] for r in rows], dtype=int),
        kind=np.array([r[2] for r in rows], dtype=int),
        gate=np.array([r[3] for r in rows], dtype=int),
        fixed_g=np.array([r[4] for r in rows], dtype=float),
        roles=roles,
        cap_min=cap_min,
        cap_max=base.cap_max,
    )
    topo.tags = tags
    return topo


def init_grown_params(topo: Topology, w1_npz: Path = W1_NPZ, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    s = np.load(w1_npz)
    n_base, e_base = topo.roles["n_base"], topo.roles["e_base"]
    E, n = topo.E, topo.n

    w = np.full(E, -2.0, dtype=np.float64)
    a = np.zeros(E, dtype=np.float64)
    b = np.zeros(E, dtype=np.float64)
    c = np.full(n, -2.0, dtype=np.float64)
    k_in = np.zeros(3, dtype=np.float64)

    w[:e_base], a[:e_base], b[:e_base], c[:n_base], k_in[:2] = s["w"], s["a"], s["b"], s["c"], s["k"]
    k_in[2] = 0.2  # K_MAX * sig(0.2) ~ 1.10

    tg = {nm: i for i, nm in enumerate(topo.tags)}
    ix = {nm: i for i, nm in enumerate(topo.names)}

    def raw_c(node_idx: int, Cval: float) -> float:
        cmin = float(topo.cap_min[node_idx])
        frac = np.clip((Cval - cmin) / (topo.cap_max - cmin), 1e-5, 1.0 - 1e-5)
        return float(np.log(frac / (1.0 - frac)))

    def set_pp(tu: str, td: str, Gv: float, av: float):
        wv = float(np.log(Gv / (1.0 - Gv)))
        w[tg[tu]], a[tg[tu]], b[tg[tu]] = wv, av, -0.5 * av
        w[tg[td]], a[tg[td]], b[tg[td]] = wv, -av, +0.5 * av

    c[ix["IN"]] = raw_c(ix["IN"], 0.0005)
    c[ix["E_IN"]] = raw_c(ix["E_IN"], 0.025)
    # Full-wave broadband rectifier on IN around 0.50 V (dead shut at 0.50 V!)
    w[tg["ein_up_p"]], a[tg["ein_up_p"]], b[tg["ein_up_p"]] = 1.0, +16.0, -11.5
    w[tg["ein_up_m"]], a[tg["ein_up_m"]], b[tg["ein_up_m"]] = 1.0, -16.0, +4.5
    w[tg["ein_leak"]] = -0.3

    # Tune 4 three-stage harmonic resonators right onto [13, 25, 38, 76] Hz!
    # Gentle afb (18..42) keeps Q~2.5-4.5 per stage -> rock-solid at dt=1ms, sharp 6th-order band-pass!
    freqs = [TONE_FREQS[cmd] for cmd in CMD_LIST]
    afb_list = [20.0, 28.0, 36.0, 44.0]
    for k, (f0, afb) in enumerate(zip(freqs, afb_list)):
        Gfb = 0.85
        Gin = 0.40
        # Slight 0.90 factor compensates mild nonlinear sigmoid compression so peak lands right on f0!
        Ck = (Gfb * (afb / 4.0) * 0.90) / (2.0 * np.pi * f0)
        for st in range(1, N_STAGES + 1):
            c[ix[f"X{st}_{k}"]] = raw_c(ix[f"X{st}_{k}"], Ck)
            c[ix[f"Y{st}_{k}"]] = raw_c(ix[f"Y{st}_{k}"], Ck)
            ain = 10.0 if st == 1 else 24.0
            set_pp(f"s{st}_in_u_{k}", f"s{st}_in_d_{k}", Gin, ain)
            set_pp(f"s{st}_fbx_u_{k}", f"s{st}_fbx_d_{k}", Gfb, -afb)
            set_pp(f"s{st}_fby_u_{k}", f"s{st}_fby_d_{k}", Gfb, +afb)
        # Quadrature full-wave envelope E_k: activates cleanly for |X3-0.5| or |Y3-0.5| > 0.04 V, zero at rest!
        c[ix[f"E{k}"]] = raw_c(ix[f"E{k}"], 0.018)
        for nm, sgn in (("xp", +1.0), ("xm", -1.0), ("yp", +1.0), ("ym", -1.0)):
            eidx = tg[f"e_{nm}_{k}"]
            w[eidx] = 1.5
            a[eidx] = sgn * 45.0
            # z = sgn*45*(v - 0.5) - 3.5 -> at rest (v=0.5): z=-3.5 (sig=0.03), at |v-0.5|=0.10: z=+1.0 (sig=0.73)!
            b[eidx] = -sgn * 0.5 * 45.0 - 3.5
        w[tg[f"e_leak_{k}"]] = -0.2

    for j in range(4):
        c[ix[f"H{j}"]] = raw_c(ix[f"H{j}"], 0.018)
        w[tg[f"h_leak_{j}"]] = 0.0
        w[tg[f"h_exc_own_{j}"]], a[tg[f"h_exc_own_{j}"]], b[tg[f"h_exc_own_{j}"]] = 2.0, 12.0, -4.5 + rng.normal(0, 0.3)
        w[tg[f"h_inh_ein_{j}"]], a[tg[f"h_inh_ein_{j}"]], b[tg[f"h_inh_ein_{j}"]] = 0.0, 10.0, -5.0
        for m in range(4):
            if m != j:
                ei = tg[f"h_inh_e_{j}_{m}"]
                w[ei], a[ei], b[ei] = 1.0, 12.0, -4.5
                el = tg[f"h_lat_{j}_{m}"]
                w[el], a[el], b[el] = 0.5, 12.0, -5.5

    # Closed at birth: w = -30, hard-off gate a = +24, b = -16
    for e in topo.roles["write_edges"]:
        w[e], a[e], b[e] = -30.0, 24.0, -16.0

    return dict(w=w, a=a, b=b, c=c, k=k_in)


def initial_grown_states(circ: GrownCircuit, B: int, rng) -> np.ndarray:
    base_topo = build_wave_topology()
    base_circ = Circuit(base_topo)
    v0 = np.zeros((B, circ.topo.n))
    v0[:, : base_topo.n] = initial_states(base_circ, B, rng)
    v0[:, circ.topo.roles["IN"]] = 0.5
    for idx in circ.topo.roles["res_nodes"]:
        v0[:, idx] = 0.5
    return v0


def make_tone_burst(
    cmd: str | None,
    t: np.ndarray,
    onset: float,
    dur: float = 0.12,
    phase: float = 0.0,
    amp: float = 1.0,
    freq_scale: float = 1.0,
    noise_std: float = 0.0,
    rng=None,
    freq_hz: float | None = None,
) -> np.ndarray:
    out = np.zeros_like(t, dtype=np.float64)
    if cmd is not None or freq_hz is not None:
        s = t - onset
        rise = min(0.015, 0.25 * dur)
        env = np.zeros_like(s)
        r = (s >= 0.0) & (s < rise)
        fl = (s >= rise) & (s < dur - rise)
        fa = (s >= dur - rise) & (s < dur)
        env[r] = 0.5 * (1.0 - np.cos(np.pi * s[r] / rise))
        env[fl] = 1.0
        env[fa] = 0.5 * (1.0 + np.cos(np.pi * (s[fa] - (dur - rise)) / rise))
        f = float(freq_hz) if freq_hz is not None else (TONE_FREQS[cmd] * freq_scale)
        out = amp * env * np.sin(2.0 * np.pi * f * np.maximum(s, 0.0) + phase)
    if noise_std > 0.0 and rng is not None:
        out = out + rng.normal(0.0, noise_std, size=out.shape)
    return out


class DifferentiableGrownCircuit(nn.Module):
    def __init__(self, topo: Topology, p_init: dict, w1_npz: Path = W1_NPZ):
        super().__init__()
        self.topo = topo
        self.w1_npz = w1_npz
        self.n_base = topo.roles["n_base"]
        self.e_base = topo.roles["e_base"]
        self.IN_idx = topo.roles["IN"]

        M = topo.incidence()
        Mf = torch.tensor(M[: topo.n], dtype=torch.float32)
        Mb = torch.tensor(M[topo.n :], dtype=torch.float32)
        bdrop = torch.tensor([V_S, 0.0], dtype=torch.float32) @ Mb

        self.register_buffer("Mf", Mf)
        self.register_buffer("Mf_abs", Mf.abs())
        self.register_buffer("bdrop", bdrop)
        self.register_buffer("fixed_mask", torch.tensor(topo.kind == FIXED, dtype=torch.bool))
        self.register_buffer("gated_mask", torch.tensor(topo.kind == GATED, dtype=torch.bool))
        self.register_buffer("gate_nodes", torch.tensor(topo.gate[topo.kind == GATED], dtype=torch.long))
        self.register_buffer("fixed_g", torch.tensor(topo.fixed_g, dtype=torch.float32))
        self.register_buffer("cap_min", torch.tensor(np.broadcast_to(topo.cap_min, (topo.n,)), dtype=torch.float32))
        self.cap_max = float(topo.cap_max)
        self.register_buffer("write_edge_idx", torch.tensor(topo.roles["write_edges"], dtype=torch.long))

        self.register_buffer("w_core", torch.tensor(p_init["w"][: self.e_base], dtype=torch.float32))
        self.register_buffer("a_core", torch.tensor(p_init["a"][: self.e_base], dtype=torch.float32))
        self.register_buffer("b_core", torch.tensor(p_init["b"][: self.e_base], dtype=torch.float32))
        self.register_buffer("c_core", torch.tensor(p_init["c"][: self.n_base], dtype=torch.float32))
        self.register_buffer("k_core", torch.tensor(p_init["k"][:2], dtype=torch.float32))

        # Train-start keeps write links HARD-OFF at rest (a=24, b=-16 -> G_off ~ 1e-7!)
        w_new = p_init["w"][self.e_base :].copy()
        a_new = p_init["a"][self.e_base :].copy()
        b_new = p_init["b"][self.e_base :].copy()
        for e in topo.roles["write_edges"]:
            idx = e - self.e_base
            w_new[idx] = 1.5
            a_new[idx] = 24.0
            b_new[idx] = -16.0
        self.w_new = nn.Parameter(torch.tensor(w_new, dtype=torch.float32))
        self.a_new = nn.Parameter(torch.tensor(a_new, dtype=torch.float32))
        self.b_new = nn.Parameter(torch.tensor(b_new, dtype=torch.float32))
        self.c_new = nn.Parameter(torch.tensor(p_init["c"][self.n_base :], dtype=torch.float32))
        self.k_new = nn.Parameter(torch.tensor(p_init["k"][2:], dtype=torch.float32))

    def _full(self):
        return (
            torch.cat([self.w_core, self.w_new]),
            torch.cat([self.a_core, self.a_new]),
            torch.cat([self.b_core, self.b_new]),
            torch.cat([self.c_core, self.c_new]),
            torch.cat([self.k_core, self.k_new]),
        )

    def export_numpy_params(self) -> dict:
        s = np.load(self.w1_npz)
        with torch.no_grad():
            w, a, b, c, k = self._full()
            out = dict(
                w=w.cpu().numpy().astype(np.float64),
                a=a.cpu().numpy().astype(np.float64),
                b=b.cpu().numpy().astype(np.float64),
                c=c.cpu().numpy().astype(np.float64),
                k=k.cpu().numpy().astype(np.float64),
            )
        out["w"][: self.e_base] = s["w"]
        out["a"][: self.e_base] = s["a"]
        out["b"][: self.e_base] = s["b"]
        out["c"][: self.n_base] = s["c"]
        out["k"][:2] = s["k"]
        return out

    def step_exp_midpoint(self, v: torch.Tensor, tone_cur: torch.Tensor, dt: float):
        w, a, b, c, k = self._full()
        C = self.cap_min + (self.cap_max - self.cap_min) * torch.sigmoid(c)
        base = torch.where(self.fixed_mask, self.fixed_g, G_MAX * torch.sigmoid(w))
        k_tone = K_MAX * torch.sigmoid(k[2])

        def _exp_euler(vs, vg, h):
            G = base.unsqueeze(0).expand(vs.shape[0], -1).clone()
            z = a[self.gated_mask] * vg[:, self.gate_nodes] + b[self.gated_mask]
            G[:, self.gated_mask] = G[:, self.gated_mask] * torch.sigmoid(z)
            drops = vs @ self.Mf + self.bdrop
            net_i = -(G * drops) @ self.Mf.T
            net_i[:, self.IN_idx] = net_i[:, self.IN_idx] + k_tone * tone_cur
            diag_L = G @ self.Mf_abs.T
            z_dt = -(diag_L / C) * h
            phi = torch.where(z_dt.abs() < 1e-5, 1.0 + 0.5 * z_dt, torch.expm1(z_dt) / torch.where(z_dt.abs() < 1e-5, torch.ones_like(z_dt), z_dt))
            return vs + h * phi * (net_i / C), G[:, self.write_edge_idx]

        vh, _ = _exp_euler(v, v, 0.5 * dt)
        return _exp_euler(v, vh, dt)


def train(seed: int = 42, steps: int = 400, batch_size: int = 24, lr: float = 0.03):
    topo = build_grown_topology()
    p_birth = init_grown_params(topo, W1_NPZ, seed=seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DifferentiableGrownCircuit(topo, p_birth)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    circ = GrownCircuit(topo)

    dt, T = 0.001, 300
    t_grid = (np.arange(T) + 0.5) * dt
    targets = {"00": (-0.11, 0.0), "01": (+0.11, 0.0), "10": (0.0, -0.14), "11": (0.0, +0.14), None: (0.0, 0.0)}
    h_idx = topo.roles["H_grow"]

    t0 = time.perf_counter()
    print(f"[run3_resonators] Seed {seed} | {topo.describe()} | freqs={TONE_FREQS} | steps={steps}, B={batch_size}", flush=True)
    for step in range(1, steps + 1):
        opt.zero_grad()
        # 16 command tones (4 per cmd) + 6 off-band rejection tones (50/60 Hz, midpoints, 2*f_top) + 2 noise-only!
        spec = [(CMD_LIST[i % 4], None) for i in range(16)] + [(None, OFF_BAND_FREQS[i % len(OFF_BAND_FREQS)]) for i in range(6)] + [(None, None), (None, None)]
        tones = np.zeros((batch_size, T), dtype=np.float32)
        d_m1 = np.zeros(batch_size, dtype=np.float32)
        d_m2 = np.zeros(batch_size, dtype=np.float32)
        qmask = np.ones((batch_size, T), dtype=np.float32)
        amask = np.zeros((batch_size, T), dtype=np.float32)
        alen = torch.ones((batch_size, 1), dtype=torch.float32)
        htgt = torch.zeros((batch_size, 4), dtype=torch.float32)

        for b_idx, (cmd, off_f) in enumerate(spec):
            onset = float(rng.uniform(0.02, 0.05))
            dur = float(rng.uniform(0.09, 0.14))
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.65, 1.50)) if cmd is not None else float(rng.uniform(0.85, 1.15))
            fs = float(rng.uniform(0.92, 1.08))
            ns = float(rng.uniform(0.0, 0.15)) if (cmd is not None or off_f is None) else float(rng.uniform(0.0, 0.05))
            if off_f is not None:
                # Slight jitter around off-band frequencies so rejection is smooth, not point-overfitted
                f_use = off_f * float(rng.uniform(0.97, 1.03))
                tones[b_idx] = make_tone_burst(None, t_grid, onset, dur, ph, amp, 1.0, ns, rng, freq_hz=f_use)
            else:
                tones[b_idx] = make_tone_burst(cmd, t_grid, onset, dur, ph, amp, fs, ns, rng)
            d_m1[b_idx], d_m2[b_idx] = targets[cmd]
            if cmd is not None:
                htgt[b_idx, CMD_LIST.index(cmd)] = 0.90
                a0 = int((onset + 0.35 * dur) / dt)
                a1 = min(T, int((onset + dur) / dt))
                amask[b_idx, a0:a1] = 1.0
                alen[b_idx, 0] = max(1.0, float(a1 - a0))
                qmask[b_idx, int(onset / dt) : min(T, int((onset + dur + 0.05) / dt))] = 0.0
            else:
                # Off-band & silence: H must stay 0 across the entire window!
                amask[b_idx, int((onset + 0.02) / dt) : min(T, int((onset + dur) / dt))] = 1.0
                alen[b_idx, 0] = max(1.0, float(amask[b_idx].sum()))

        v0_np = initial_grown_states(circ, batch_size, rng)
        v0_np[:, topo.roles["M1"]] = rng.uniform(0.45, 0.78, batch_size)
        v0_np[:, topo.roles["M2"]] = rng.uniform(0.30, 0.72, batch_size)
        v = torch.tensor(v0_np, dtype=torch.float32)
        m10, m20 = v[:, topo.roles["M1"]].clone(), v[:, topo.roles["M2"]].clone()
        tones_t = torch.tensor(tones, dtype=torch.float32)
        qm_t = torch.tensor(qmask, dtype=torch.float32)
        am_t = torch.tensor(amask, dtype=torch.float32)

        h_sum = torch.zeros((batch_size, 4), dtype=torch.float32)
        h_q = torch.tensor(0.0)
        g_q = torch.tensor(0.0)
        for s_idx in range(T):
            v, g_wr = model.step_exp_midpoint(v, tones_t[:, s_idx], dt)
            h4 = v[:, h_idx]
            h_sum = h_sum + h4 * am_t[:, s_idx : s_idx + 1]
            h_q = h_q + ((h4 ** 2).mean(dim=-1) * qm_t[:, s_idx]).mean()
            g_q = g_q + (g_wr.sum(dim=-1) * qm_t[:, s_idx]).mean()
        h_q, g_q = h_q / T, g_q / T
        h_act = h_sum / alen

        got_dm1 = v[:, topo.roles["M1"]] - m10
        got_dm2 = v[:, topo.roles["M2"]] - m20
        t_dm1, t_dm2 = torch.tensor(d_m1, dtype=torch.float32), torch.tensor(d_m2, dtype=torch.float32)

        w_full, _, b_full, _, _ = model._full()
        wr_idx = model.write_edge_idx
        g_zero = G_MAX * torch.sigmoid(w_full[wr_idx]) * torch.sigmoid(b_full[wr_idx])
        loss_hold = (g_zero.sum() * 1000.0) ** 2

        loss_h = F.mse_loss(h_act, htgt) + 3.0 * h_q
        loss_shift = F.mse_loss(got_dm1, t_dm1) + F.mse_loss(got_dm2, t_dm2)
        loss_zero = ((got_dm1 ** 2) * (t_dm1 == 0).float()).mean() + ((got_dm2 ** 2) * (t_dm2 == 0).float()).mean()
        loss = 2.5 * loss_h + 70.0 * loss_shift + 120.0 * loss_zero + 150.0 * g_q + 0.5 * loss_hold
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)

        prog = (step - 1) / max(1, steps - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.step()

        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                ok_cmd = ok_rej = 0
                for b_idx, (cmd, off_f) in enumerate(spec):
                    d1, d2 = float(got_dm1[b_idx]), float(got_dm2[b_idx])
                    if cmd is None:
                        ok_rej += int(abs(d1) < 0.01 and abs(d2) < 0.01)
                    elif cmd in ("00", "01"):
                        ok_cmd += int((-1 if cmd == "00" else 1) * d1 > 0.03 and abs(d2) < 0.015)
                    else:
                        ok_cmd += int((-1 if cmd == "10" else 1) * d2 > 0.03 and abs(d1) < 0.015)
            print(
                f"  step {step:3d}/{steps} | loss={loss.item():.4f} | shift_rmse={math.sqrt(loss_shift.item()):.4f} V "
                f"| quiet_G={g_q.item():.6f} | cmd={ok_cmd}/16 rej={ok_rej}/8 ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    p_out = model.export_numpy_params()
    out_w = CIRCUIT_ROOT / "runs" / f"grow_run3_resonators_s{seed}.npz"
    np.savez(out_w, **p_out)
    print(f"[run3_resonators] Saved {out_w}", flush=True)
    return out_w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=400)
    a = ap.parse_args()
    train(seed=a.seed, steps=a.steps)
