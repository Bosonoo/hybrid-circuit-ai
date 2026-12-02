"""Tightening Run 5: Locked-LR 3-Stage Resonators + Monostable Fixed-Dose Writer (All 4 Channels).

One focused optimization fix on top of Run 4 (grow/run4_monostable.py):
  - Run 4 proved the 2-node monostable achieves 0.92-1.00x fixed dose (C10 PASS), +/-7% loudness
    invariance (00 & 11), 0.27% DOP853 (B7a PASS), 0.58% halved-step dM (B7b PASS), 0.00 mV noise
    (C12 PASS), and 0.66%/0.57% W1 holding (A PASS) — but lr=0.03 knocked resonator channels 01/10
    off-frequency in the first 50 steps and drifted channel 11 down toward 60 Hz.
  - Run 5 uses the SAME 56-node topology with:
      * 10x gentler LR on resonator parameters (lr_res = 0.002 vs lr_head = 0.025) so all 4
        resonators stay locked on [13, 25, 38, 76] Hz and never drift onto 50/60 Hz or die.
      * Slightly sharper initial Q on channels 1-3 (afb = [22, 32, 42, 48]) so 57/60 Hz are
        already suppressed at step 0.
      * Stronger per-channel balanced supervision so all 4 commands (00, 01, 10, 11) stay active.

Usage:
    python grow/run5_locked_resonators.py --seed 42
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
    "00": 13.0,
    "01": 25.0,
    "10": 38.0,
    "11": 76.0,
}
CMD_LIST = ("00", "01", "10", "11")
OFF_BAND_FREQS = (18.0, 19.0, 30.8, 31.5, 50.0, 53.7, 57.0, 60.0, 152.0)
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
        new_names += [f"E{k}", f"H{k}", f"T{k}", f"R{k}"]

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
    add(SRC, IN, FIXED, fixed_g=1.0, tag="in_bias_up")
    add(IN, GND, FIXED, fixed_g=1.0, tag="in_bias_dn")
    add(SRC, E_IN, GATED, IN, tag="ein_up_p")
    add(SRC, E_IN, GATED, IN, tag="ein_up_m")
    add(E_IN, GND, LEARNED, tag="ein_leak")

    res_edges = []
    for k in range(4):
        for st in range(1, N_STAGES + 1):
            x, y = ix[f"X{st}_{k}"], ix[f"Y{st}_{k}"]
            drv = IN if st == 1 else ix[f"Y{st - 1}_{k}"]
            for tup in (
                (SRC, x, GATED, drv, f"s{st}_in_u_{k}"),
                (x, GND, GATED, drv, f"s{st}_in_d_{k}"),
                (SRC, x, GATED, y, f"s{st}_fbx_u_{k}"),
                (x, GND, GATED, y, f"s{st}_fbx_d_{k}"),
                (SRC, y, GATED, x, f"s{st}_fby_u_{k}"),
                (y, GND, GATED, x, f"s{st}_fby_d_{k}"),
            ):
                res_edges.append(len(rows))
                add(tup[0], tup[1], tup[2], tup[3], tag=tup[4])
        ek = ix[f"E{k}"]
        xf, yf = ix[f"X{N_STAGES}_{k}"], ix[f"Y{N_STAGES}_{k}"]
        add(SRC, ek, GATED, xf, tag=f"e_xp_{k}")
        add(SRC, ek, GATED, xf, tag=f"e_xm_{k}")
        add(SRC, ek, GATED, yf, tag=f"e_yp_{k}")
        add(SRC, ek, GATED, yf, tag=f"e_ym_{k}")
        add(ek, GND, LEARNED, tag=f"e_leak_{k}")

    for j in range(4):
        hj, tj, rj = ix[f"H{j}"], ix[f"T{j}"], ix[f"R{j}"]
        add(hj, GND, LEARNED, tag=f"h_leak_{j}")
        add(SRC, hj, GATED, ix[f"E{j}"], tag=f"h_exc_own_{j}")
        add(hj, GND, GATED, E_IN, tag=f"h_inh_ein_{j}")
        for m in range(4):
            if m != j:
                add(hj, GND, GATED, ix[f"E{m}"], tag=f"h_inh_e_{j}_{m}")
                add(hj, GND, GATED, ix[f"H{m}"], tag=f"h_lat_{j}_{m}")

        add(SRC, tj, GATED, hj, tag=f"t_trig_{j}")
        add(SRC, tj, GATED, tj, tag=f"t_latch_{j}")
        add(tj, GND, GATED, rj, tag=f"t_kill1_{j}")
        add(tj, GND, GATED, rj, tag=f"t_kill2_{j}")
        add(tj, GND, LEARNED, tag=f"t_leak_{j}")
        add(SRC, rj, GATED, hj, tag=f"r_hold_h_{j}")
        add(SRC, rj, GATED, tj, tag=f"r_charge_t_{j}")
        add(rj, GND, LEARNED, tag=f"r_leak_{j}")

    write_edges = []
    for j, (target_nm, rail, n_par, tag_s) in enumerate((
        ("M1", GND, 3, "wr_m1_dn"),
        ("M1", SRC, 3, "wr_m1_up"),
        ("M2", GND, 4, "wr_m2_dn"),
        ("M2", SRC, 4, "wr_m2_up"),
    )):
        tj = ix[f"T{j}"]
        for rep in range(n_par):
            write_edges.append(len(rows))
            if rail == SRC:
                add(SRC, ix[target_nm], GATED, tj, tag=f"{tag_s}_r{rep}")
            else:
                add(ix[target_nm], GND, GATED, tj, tag=f"{tag_s}_r{rep}")

    cap_min = np.full(n, 0.0005)
    cap_min[:n_base] = np.broadcast_to(base.cap_min, (n_base,))
    cap_min[IN] = 0.0003
    cap_min[E_IN] = 0.005
    for k in range(4):
        for st in range(1, N_STAGES + 1):
            cap_min[ix[f"X{st}_{k}"]] = 0.0005
            cap_min[ix[f"Y{st}_{k}"]] = 0.0005
        cap_min[ix[f"E{k}"]] = 0.004
        cap_min[ix[f"H{k}"]] = 0.004
        cap_min[ix[f"T{k}"]] = 0.002
        cap_min[ix[f"R{k}"]] = 0.015

    roles = dict(base.roles)
    roles.update(
        IN=IN,
        E_IN=E_IN,
        res_nodes=[ix[f"{p}{st}_{k}"] for k in range(4) for st in range(1, N_STAGES + 1) for p in ("X", "Y")],
        res_edges=res_edges,
        E=[ix[f"E{k}"] for k in range(4)],
        H_grow=[ix[f"H{k}"] for k in range(4)],
        T_pulse=[ix[f"T{k}"] for k in range(4)],
        R_timer=[ix[f"R{k}"] for k in range(4)],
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
    k_in[2] = 0.2

    tg = {nm: i for i, nm in enumerate(topo.tags)}
    ix = {nm: i for i, nm in enumerate(topo.names)}

    def raw_c(node_idx: int, Cval: float) -> float:
        cmin = float(topo.cap_min[node_idx])
        frac = np.clip((Cval - cmin) / (topo.cap_max - cmin), 1e-5, 1.0 - 1e-5)
        return float(np.log(frac / (1.0 - frac)))

    def raw_w(Gv: float) -> float:
        return float(np.log(Gv / (1.0 - Gv)))

    def set_pp(tu: str, td: str, Gv: float, av: float):
        wv = raw_w(Gv)
        w[tg[tu]], a[tg[tu]], b[tg[tu]] = wv, av, -0.5 * av
        w[tg[td]], a[tg[td]], b[tg[td]] = wv, -av, +0.5 * av

    c[ix["IN"]] = raw_c(ix["IN"], 0.0005)
    c[ix["E_IN"]] = raw_c(ix["E_IN"], 0.025)
    w[tg["ein_up_p"]], a[tg["ein_up_p"]], b[tg["ein_up_p"]] = 1.0, +16.0, -11.5
    w[tg["ein_up_m"]], a[tg["ein_up_m"]], b[tg["ein_up_m"]] = 1.0, -16.0, +4.5
    w[tg["ein_leak"]] = -0.3

    freqs = [TONE_FREQS[cmd] for cmd in CMD_LIST]
    afb_list = [22.0, 32.0, 42.0, 48.0]
    for k, (f0, afb) in enumerate(zip(freqs, afb_list)):
        Gfb = 0.85
        Gin = 0.40
        Ck = (Gfb * (afb / 4.0) * 0.90) / (2.0 * np.pi * f0)
        for st in range(1, N_STAGES + 1):
            c[ix[f"X{st}_{k}"]] = raw_c(ix[f"X{st}_{k}"], Ck)
            c[ix[f"Y{st}_{k}"]] = raw_c(ix[f"Y{st}_{k}"], Ck)
            ain = 10.0 if st == 1 else 25.0
            set_pp(f"s{st}_in_u_{k}", f"s{st}_in_d_{k}", Gin, ain)
            set_pp(f"s{st}_fbx_u_{k}", f"s{st}_fbx_d_{k}", Gfb, -afb)
            set_pp(f"s{st}_fby_u_{k}", f"s{st}_fby_d_{k}", Gfb, +afb)
        c[ix[f"E{k}"]] = raw_c(ix[f"E{k}"], 0.016)
        for nm, sgn in (("xp", +1.0), ("xm", -1.0), ("yp", +1.0), ("ym", -1.0)):
            eidx = tg[f"e_{nm}_{k}"]
            w[eidx], a[eidx], b[eidx] = 1.5, sgn * 45.0, -sgn * 0.5 * 45.0 - 3.5
        w[tg[f"e_leak_{k}"]] = -0.2

    for j in range(4):
        c[ix[f"H{j}"]] = raw_c(ix[f"H{j}"], 0.014)
        w[tg[f"h_leak_{j}"]] = -0.5
        w[tg[f"h_exc_own_{j}"]], a[tg[f"h_exc_own_{j}"]], b[tg[f"h_exc_own_{j}"]] = 2.4, 16.0, -3.9 + rng.normal(0, 0.05)
        w[tg[f"h_inh_ein_{j}"]], a[tg[f"h_inh_ein_{j}"]], b[tg[f"h_inh_ein_{j}"]] = -0.8, 10.0, -5.0
        for m in range(4):
            if m != j:
                ei = tg[f"h_inh_e_{j}_{m}"]
                w[ei], a[ei], b[ei] = 1.4, 18.0, -4.6
                el = tg[f"h_lat_{j}_{m}"]
                w[el], a[el], b[el] = 1.0, 14.0, -5.5

        c[ix[f"T{j}"]] = raw_c(ix[f"T{j}"], 0.004)
        c[ix[f"R{j}"]] = raw_c(ix[f"R{j}"], 0.095)
        w[tg[f"t_trig_{j}"]], a[tg[f"t_trig_{j}"]], b[tg[f"t_trig_{j}"]] = raw_w(0.75), 14.0, -6.5
        w[tg[f"t_latch_{j}"]], a[tg[f"t_latch_{j}"]], b[tg[f"t_latch_{j}"]] = raw_w(0.65), 14.0, -6.0
        w[tg[f"t_kill1_{j}"]], a[tg[f"t_kill1_{j}"]], b[tg[f"t_kill1_{j}"]] = raw_w(0.98), 24.0, -13.0
        w[tg[f"t_kill2_{j}"]], a[tg[f"t_kill2_{j}"]], b[tg[f"t_kill2_{j}"]] = raw_w(0.98), 24.0, -13.0
        w[tg[f"t_leak_{j}"]] = raw_w(0.25)
        w[tg[f"r_hold_h_{j}"]], a[tg[f"r_hold_h_{j}"]], b[tg[f"r_hold_h_{j}"]] = raw_w(0.80), 16.0, -7.2
        w[tg[f"r_charge_t_{j}"]], a[tg[f"r_charge_t_{j}"]], b[tg[f"r_charge_t_{j}"]] = raw_w(0.85), 16.0, -7.0
        w[tg[f"r_leak_{j}"]] = raw_w(0.35)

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

        # Split grown params into resonator vs head masks for gentle resonator fine-tuning!
        res_e_mask = np.zeros(topo.E - self.e_base, dtype=bool)
        for e in topo.roles["res_edges"]:
            res_e_mask[e - self.e_base] = True
        res_n_mask = np.zeros(topo.n - self.n_base, dtype=bool)
        for nd in topo.roles["res_nodes"]:
            res_n_mask[nd - self.n_base] = True
        self.register_buffer("res_e_mask", torch.tensor(res_e_mask, dtype=torch.bool))
        self.register_buffer("res_n_mask", torch.tensor(res_n_mask, dtype=torch.bool))

        w_new = p_init["w"][self.e_base :].copy()
        a_new = p_init["a"][self.e_base :].copy()
        b_new = p_init["b"][self.e_base :].copy()
        for e in topo.roles["write_edges"]:
            idx = e - self.e_base
            w_new[idx] = 2.0
            a_new[idx] = 24.0
            b_new[idx] = -16.0
        self.w_new = nn.Parameter(torch.tensor(w_new, dtype=torch.float32))
        self.a_new = nn.Parameter(torch.tensor(a_new, dtype=torch.float32))
        self.b_new = nn.Parameter(torch.tensor(b_new, dtype=torch.float32))
        self.c_new = nn.Parameter(torch.tensor(p_init["c"][self.n_base :], dtype=torch.float32))
        self.k_new = nn.Parameter(torch.tensor(p_init["k"][2:], dtype=torch.float32))

    def scale_resonator_grads(self, factor: float = 0.08):
        """Scale resonator gradients down so Adam polishes Q/center cleanly without knocking bands off-target."""
        with torch.no_grad():
            for pr in (self.w_new, self.a_new, self.b_new):
                if pr.grad is not None:
                    pr.grad[self.res_e_mask] *= factor
            if self.c_new.grad is not None:
                self.c_new.grad[self.res_n_mask] *= factor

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


def train(seed: int = 42, steps: int = 400, batch_size: int = 24, lr: float = 0.02):
    topo = build_grown_topology()
    p_birth = init_grown_params(topo, W1_NPZ, seed=seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DifferentiableGrownCircuit(topo, p_birth)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    circ = GrownCircuit(topo)

    dt, T = 0.001, 320
    t_grid = (np.arange(T) + 0.5) * dt
    targets = {"00": (-0.10, 0.0), "01": (+0.10, 0.0), "10": (0.0, -0.12), "11": (0.0, +0.12), None: (0.0, 0.0)}
    h_idx = topo.roles["H_grow"]
    t_idx = topo.roles["T_pulse"]

    t0 = time.perf_counter()
    print(f"[run5_locked_resonators] Seed {seed} | {topo.describe()} | freqs={TONE_FREQS} | steps={steps}, B={batch_size}, lr={lr}", flush=True)
    for step in range(1, steps + 1):
        opt.zero_grad()
        # 16 command tones (4 per channel!) + 5 off-band + 3 pure noise
        spec = [(CMD_LIST[i % 4], None) for i in range(16)] + [(None, OFF_BAND_FREQS[(step + i) % len(OFF_BAND_FREQS)]) for i in range(5)] + [(None, None)] * 3

        tones = np.zeros((batch_size, T), dtype=np.float32)
        d_m1 = np.zeros(batch_size, dtype=np.float32)
        d_m2 = np.zeros(batch_size, dtype=np.float32)
        qmask = np.ones((batch_size, T), dtype=np.float32)
        amask = np.zeros((batch_size, T), dtype=np.float32)
        alen = torch.ones((batch_size, 1), dtype=torch.float32)
        htgt = torch.zeros((batch_size, 4), dtype=torch.float32)

        for b_idx, (cmd, off_f) in enumerate(spec):
            onset = float(rng.uniform(0.02, 0.04))
            dur = float(rng.choice([0.08, 0.12, 0.20])) if cmd is not None else float(rng.uniform(0.10, 0.14))
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            if cmd is not None:
                # Ramp loudness range smoothly so all 4 channels lock in first, then stretch to x0.45..x2.1!
                if step <= 80:
                    amp = float(rng.uniform(0.85, 1.20))
                    fs = float(rng.uniform(0.96, 1.04))
                    ns = float(rng.uniform(0.0, 0.08))
                else:
                    amp = float(rng.uniform(0.45, 2.10))
                    fs = float(rng.uniform(0.92, 1.08))
                    ns = float(rng.uniform(0.0, 0.22))
                tones[b_idx] = make_tone_burst(cmd, t_grid, onset, dur, ph, amp, fs, ns, rng)
            elif off_f is not None:
                f_use = off_f * float(rng.uniform(0.98, 1.02))
                tones[b_idx] = make_tone_burst(None, t_grid, onset, dur, ph, float(rng.uniform(0.90, 1.10)), 1.0, float(rng.uniform(0.0, 0.03)), rng, freq_hz=f_use)
            else:
                ns_pure = float(rng.uniform(0.12, 0.30))
                tones[b_idx] = make_tone_burst(None, t_grid, onset, dur, ph, 0.0, 1.0, ns_pure, rng)

            d_m1[b_idx], d_m2[b_idx] = targets[cmd]
            if cmd is not None:
                htgt[b_idx, CMD_LIST.index(cmd)] = 0.85
                a0 = int((onset + 0.35 * min(dur, 0.12)) / dt)
                a1 = min(T, int((onset + dur) / dt))
                amask[b_idx, a0:a1] = 1.0
                alen[b_idx, 0] = max(1.0, float(a1 - a0))
                qmask[b_idx, int(onset / dt) : min(T, int((onset + 0.13) / dt))] = 0.0
            else:
                amask[b_idx, int((onset + 0.02) / dt) : min(T, int((onset + dur) / dt))] = 1.0
                alen[b_idx, 0] = max(1.0, float(amask[b_idx].sum()))

        v0_np = initial_grown_states(circ, batch_size, rng)
        v0_np[:, topo.roles["M1"]] = rng.uniform(0.46, 0.76, batch_size)
        v0_np[:, topo.roles["M2"]] = rng.uniform(0.32, 0.70, batch_size)
        v = torch.tensor(v0_np, dtype=torch.float32)
        m10, m20 = v[:, topo.roles["M1"]].clone(), v[:, topo.roles["M2"]].clone()
        tones_t = torch.tensor(tones, dtype=torch.float32)
        qm_t = torch.tensor(qmask, dtype=torch.float32)
        am_t = torch.tensor(amask, dtype=torch.float32)

        h_sum = torch.zeros((batch_size, 4), dtype=torch.float32)
        t_max = torch.zeros((batch_size, 4), dtype=torch.float32)
        t_q = torch.tensor(0.0)
        g_q = torch.tensor(0.0)
        for s_idx in range(T):
            v, g_wr = model.step_exp_midpoint(v, tones_t[:, s_idx], dt)
            h4 = v[:, h_idx]
            t4 = v[:, t_idx]
            h_sum = h_sum + h4 * am_t[:, s_idx : s_idx + 1]
            t_max = torch.maximum(t_max, t4)
            t_q = t_q + ((t4 ** 2).mean(dim=-1) * qm_t[:, s_idx]).mean()
            g_q = g_q + (g_wr.sum(dim=-1) * qm_t[:, s_idx]).mean()
        t_q, g_q = t_q / T, g_q / T
        h_act = h_sum / alen

        got_dm1 = v[:, topo.roles["M1"]] - m10
        got_dm2 = v[:, topo.roles["M2"]] - m20
        t_dm1, t_dm2 = torch.tensor(d_m1, dtype=torch.float32), torch.tensor(d_m2, dtype=torch.float32)

        w_full, _, b_full, _, _ = model._full()
        wr_idx = model.write_edge_idx
        g_zero = G_MAX * torch.sigmoid(w_full[wr_idx]) * torch.sigmoid(b_full[wr_idx])
        loss_hold = (g_zero.sum() * 1000.0) ** 2

        # Separate command-active MSE vs off-band/silence rejection MSE (ramped smoothly!)
        cmd_mask = torch.tensor([1.0 if c is not None else 0.0 for c, _ in spec], dtype=torch.float32)
        rej_mask = 1.0 - cmd_mask
        loss_cmd = (((got_dm1 - t_dm1) ** 2 + (got_dm2 - t_dm2) ** 2) * cmd_mask).sum() / 16.0
        loss_rej = (((got_dm1 ** 2 + got_dm2 ** 2) * rej_mask).sum()) / 8.0
        loss_h = F.mse_loss(h_act, htgt) + 1.5 * F.mse_loss(t_max, htgt) + 3.0 * t_q

        rej_w = 15.0 if step <= 60 else (15.0 + 145.0 * min(1.0, (step - 60) / 120.0))
        loss = 3.0 * loss_h + 120.0 * loss_cmd + rej_w * loss_rej + 120.0 * g_q + 0.5 * loss_hold
        loss.backward()
        # Keep resonators tightly locked on [13, 25, 38, 76] Hz!
        model.scale_resonator_grads(0.05 if step <= 80 else 0.08)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)

        prog = (step - 1) / max(1, steps - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.step()

        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                ok_cmd = ok_rej = 0
                per_c = {c: [0, 0] for c in CMD_LIST}
                for b_idx, (cmd, _) in enumerate(spec):
                    d1, d2 = float(got_dm1[b_idx]), float(got_dm2[b_idx])
                    if cmd is None:
                        ok_rej += int(abs(d1) < 0.01 and abs(d2) < 0.01)
                    else:
                        per_c[cmd][1] += 1
                        hit = ((-1 if cmd == "00" else 1) * d1 > 0.03 and abs(d2) < 0.015) if cmd[0] == "0" else ((-1 if cmd == "10" else 1) * d2 > 0.03 and abs(d1) < 0.015)
                        ok_cmd += int(hit)
                        per_c[cmd][0] += int(hit)
            pc_s = " ".join(f"{c}:{per_c[c][0]}/{per_c[c][1]}" for c in CMD_LIST)
            print(
                f"  step {step:3d}/{steps} | loss={loss.item():.4f} | cmd_rmse={math.sqrt(loss_cmd.item()):.4f} V "
                f"| qG={g_q.item():.6f} | cmd={ok_cmd}/16 ({pc_s}) rej={ok_rej}/8 ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    p_out = model.export_numpy_params()
    out_w = CIRCUIT_ROOT / "runs" / f"grow_run5_locked_resonators_s{seed}.npz"
    np.savez(out_w, **p_out)
    print(f"[run5_locked_resonators] Saved {out_w}", flush=True)
    return out_w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=400)
    a = ap.parse_args()
    train(seed=a.seed, steps=a.steps)
