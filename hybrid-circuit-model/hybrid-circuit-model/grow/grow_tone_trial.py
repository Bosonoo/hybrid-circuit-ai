"""Trial 1: Growing a Zero-Load Raw-Tone Sensory Cluster Around Frozen W1.

Pure conductance-circuit physics (C_i dv_i/dt = sum_j G_ij(v)(v_j - v_i) + I_i):
  - Core (nodes 0..13, edges 0..41): W1 wave circuit loaded from runs/w1_final.npz, 100% FROZEN.
  - Grown sensory cluster (nodes 14..38, 25 new nodes):
      * IN       : single raw analog tone wire (biased at 0.5 V; AC-driven by raw sine bursts)
      * FA0..FA5 : 1st-stage RC low-pass filter bank (diverse learned capacitances C)
      * FB0..FB5 : 2nd-stage RC low-pass cascade (12 dB/oct sharp frequency rolloff)
      * E0..E5   : gated half-wave envelope/peak rectifiers reading FB0..FB5 (plus E_in reading IN)
      * H0..H5   : decision / lateral-inhibition layer reading E0..E5 (and zero-load gate-reading W1's A1)
      * Closed-at-birth gated writes from H0..H5 directly onto W1's memory nodes (M1, M2) via SRC/GND.
  - Zero plain links touch frozen W1 (zero current loading).
  - All write links into W1 start closed (w = -30.0 -> G ~ 1e-13), verified bit-exact at birth.
  - Trains ONLY the new sensory cluster on CPU PyTorch (unconditionally stable exponential-midpoint ODE),
    then exports to exact NumPy Circuit(topo) and verifies on exact_step & SciPy DOP853:
      1. Birth identity check vs standalone W1 (< 1e-10 V).
      2. Raw single-wire tone commands (18 / 40 / 85 / 180 Hz, zero DC offset, equal amplitude)
         driving W1's real wave outputs (OUT1 duty/brightness & OUT2 pulse rate).
      3. Generalization under unseen random phases, unseen burst durations (80 ms, 180 ms),
         unseen pitch detuning (+/-8%), and unseen wire noise (sigma = 0.05..0.30).
      4. Zero-regression: full original 7/7 test_w1_waves.py suite on the old (W, D) command path!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CIRCUIT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CIRCUIT_ROOT))

from model.circuit import FIXED, G_MAX, GATED, K_MAX, LEARNED, V_S, Circuit, Topology  # noqa: E402
from model.update import exact_step, reference, reference_method, simulate  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.streams import COMMANDS, make_events, stream_fn  # noqa: E402
from tasks.waves import WaveConfig, brightness, initial_states, log_rate, top_mean  # noqa: E402

# 4 raw-wire tone frequencies (Hz): zero DC mean, identical amplitude!
TONE_FREQS = {
    "00": 18.0,   # line 1 down (dimmer)
    "01": 40.0,   # line 1 up   (brighter)
    "10": 85.0,   # line 2 down (slower)
    "11": 180.0,  # line 2 up   (faster)
}
CMD_LIST = ("00", "01", "10", "11")
N_FILT = 6
N_DEC = 6


class GrownCircuit(Circuit):
    """Exact Circuit subclass adding a 3rd raw-tone current input on node IN while keeping (W, D) intact."""

    def __init__(self, topo: Topology):
        super().__init__(topo)
        self.IN = topo.roles["IN"]

    def injected(self, p, u):
        """u is either (B, 2) = (W, D) for original W1 tests, or (B, 3) = (W, D, tone_wire)."""
        I = np.zeros(u.shape[:-1] + (self.topo.n,))
        k = self.input_gain(p)
        I[..., self.W] = k[0] * u[..., 0]
        I[..., self.D] = k[1] * u[..., 1]
        if u.shape[-1] >= 3:
            I[..., self.IN] = k[2] * u[..., 2]
        return I


def build_grown_topology():
    """Attach a 25-node pure-conductance raw-tone sensory cluster around frozen W1 (14 nodes)."""
    base = build_wave_topology()
    n_base = base.n
    e_base = base.E

    new_names = (
        ["IN", "E_IN"]
        + [f"FA{i}" for i in range(N_FILT)]
        + [f"FB{i}" for i in range(N_FILT)]
        + [f"E{i}" for i in range(N_FILT)]
        + [f"H{i}" for i in range(N_DEC)]
    )
    names = list(base.names) + new_names
    ix = {nm: i for i, nm in enumerate(names)}
    n = len(names)
    SRC, GND = n, n + 1

    # Remap base edges' SRC/GND indices to the grown graph's SRC/GND
    rows = []
    tags = []
    for e in range(e_base):
        i, j = int(base.edges[e, 0]), int(base.edges[e, 1])
        i = SRC if i == base.src else (GND if i == base.gnd else i)
        j = SRC if j == base.src else (GND if j == base.gnd else j)
        rows.append((i, j, int(base.kind[e]), int(base.gate[e]), float(base.fixed_g[e])))
        tags.append(f"core_{base.tags[e]}")

    def add(i, j, kind=LEARNED, gate=-1, fixed_g=0.0, tag=""):
        rows.append((i, j, kind, gate, fixed_g))
        tags.append(tag)

    IN = ix["IN"]
    E_IN = ix["E_IN"]
    # 1. Input node IN: symmetric fixed pull-up/pull-down holds resting voltage cleanly at 0.50 V
    add(SRC, IN, FIXED, fixed_g=1.0, tag="in_bias_up")
    add(IN, GND, FIXED, fixed_g=1.0, tag="in_bias_dn")
    # Broadband tone-presence rectifier reading IN directly (detects ALL frequencies including 180 Hz!)
    add(SRC, E_IN, GATED, IN, tag="env_in_up")
    add(E_IN, GND, LEARNED, tag="env_in_leak")

    # 2. Two-stage RC low-pass filter bank (isolated from IN via gated followers so IN isn't loaded,
    #    followed by pure passive RC stages FA_k -> FB_k with zero DC loss!)
    for k in range(N_FILT):
        fa, fb, ek = ix[f"FA{k}"], ix[f"FB{k}"], ix[f"E{k}"]
        # Stage 1: gated buffer driven by IN (push-pull onto FA_k), zero loading on IN
        add(SRC, fa, GATED, IN, tag=f"fa_up_{k}")
        add(fa, GND, GATED, IN, tag=f"fa_dn_{k}")
        # Stage 2: pure passive RC link FA_k <-> FB_k (12 dB/oct rolloff, exact DC preservation)
        add(fa, fb, LEARNED, tag=f"rc_ab_{k}")
        add(fb, GND, LEARNED, tag=f"fb_leak_{k}")
        # Envelope / peak rectifier E_k: gated pull-up when FB_k peaks high + fast leak to GND
        add(SRC, ek, GATED, fb, tag=f"env_up_{k}")
        add(ek, GND, LEARNED, tag=f"env_leak_{k}")

    # 3. Decision / classifier cluster H0..H5 (reads E_IN + E0..E5 through gates + zero-load clock gate from W1.A1)
    all_env = [E_IN] + [ix[f"E{k}"] for k in range(N_FILT)]
    for j in range(N_DEC):
        hj = ix[f"H{j}"]
        add(hj, GND, LEARNED, tag=f"h_leak_{j}")
        for k, ek in enumerate(all_env):
            add(SRC, hj, GATED, ek, tag=f"h_exc_{j}_{k}")
            add(hj, GND, GATED, ek, tag=f"h_inh_{j}_{k}")
        # Lateral inhibition between H nodes for crisp winner-take-all
        for m in range(N_DEC):
            if m != j:
                add(hj, GND, GATED, ix[f"H{m}"], tag=f"h_lat_{j}_{m}")
        # Zero-load gate read of frozen W1's ring node A1 (demonstrates non-loading core read!)
        add(SRC, hj, GATED, ix["A1"], tag=f"h_read_a1_{j}")

    # 4. Closed-at-birth gated writes from H0..H3 directly onto W1's memory nodes (M1, M2)
    #    H0 -> M1 down (00), H1 -> M1 up (01), H2 -> M2 down (10), H3 -> M2 up (11)
    #    3 parallel G_MAX=1.0 transistor links per channel match W1's native write current
    #    (since SRC/GND has 0.5 V drive vs D's 1.5 V swing), all closed at birth (w=-30).
    write_edge_indices = []
    for j, (target_nm, rail, tag_s) in enumerate((
        ("M1", GND, "wr_m1_dn_0"),
        ("M1", SRC, "wr_m1_up_1"),
        ("M2", GND, "wr_m2_dn_2"),
        ("M2", SRC, "wr_m2_up_3"),
    )):
        hj = ix[f"H{j}"]
        for rep in range(3):
            write_edge_indices.append(len(rows))
            if rail == SRC:
                add(SRC, ix[target_nm], GATED, hj, tag=f"{tag_s}_r{rep}")
            else:
                add(ix[target_nm], GND, GATED, hj, tag=f"{tag_s}_r{rep}")

    cap_min = np.full(n, 0.0005)
    cap_min[:n_base] = np.broadcast_to(base.cap_min, (n_base,))
    cap_min[IN] = 0.0002
    cap_min[E_IN] = 0.005
    for k in range(N_FILT):
        cap_min[ix[f"FA{k}"]] = 0.0003
        cap_min[ix[f"FB{k}"]] = 0.0003
        cap_min[ix[f"E{k}"]] = 0.005
    for j in range(N_DEC):
        cap_min[ix[f"H{j}"]] = 0.008

    roles = dict(base.roles)
    roles.update(
        IN=IN,
        FA=[ix[f"FA{k}"] for k in range(N_FILT)],
        FB=[ix[f"FB{k}"] for k in range(N_FILT)],
        E=[ix[f"E{k}"] for k in range(N_FILT)],
        H_grow=[ix[f"H{j}"] for j in range(N_DEC)],
        n_base=n_base,
        e_base=e_base,
        write_edges=write_edge_indices,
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


def init_grown_params(topo: Topology, w1_npz: Path, seed: int = 0) -> dict:
    """Copy frozen W1 params verbatim; initialize new sensory cluster with closed-at-birth writes."""
    rng = np.random.default_rng(seed)
    s = np.load(w1_npz)
    n_base = topo.roles["n_base"]
    e_base = topo.roles["e_base"]
    E, n = topo.E, topo.n

    w = np.full(E, -2.0)
    a = np.zeros(E)
    b = np.zeros(E)
    c = np.full(n, -2.0)
    k_in = np.zeros(3)

    # Exact copy of frozen W1 core
    w[:e_base] = s["w"]
    a[:e_base] = s["a"]
    b[:e_base] = s["b"]
    c[:n_base] = s["c"]
    k_in[:2] = s["k"]
    k_in[2] = 0.5  # tone wire gain (~1.25)

    tag_to_e = {tg: i for i, tg in enumerate(topo.tags)}
    ix = {nm: i for i, nm in enumerate(topo.names)}

    # Fast input node IN & broadband envelope E_IN
    c[ix["IN"]] = -8.0
    c[ix["E_IN"]] = -4.2
    e_eiu = tag_to_e["env_in_up"]
    w[e_eiu], a[e_eiu], b[e_eiu] = 1.8, +14.0, -9.5
    w[tag_to_e["env_in_leak"]] = -0.5

    # Logarithmically spaced RC filter-bank capacitances spanning ~10 Hz to ~250 Hz
    target_caps = [0.0005, 0.0012, 0.0028, 0.0065, 0.015, 0.035]
    for k in range(N_FILT):
        cmin = float(topo.cap_min[ix[f"FA{k}"]])
        tc = target_caps[k]
        frac = np.clip((tc - cmin) / (topo.cap_max - cmin), 1e-4, 1.0 - 1e-4)
        c_raw = float(np.log(frac / (1.0 - frac)))
        c[ix[f"FA{k}"]] = c_raw
        c[ix[f"FB{k}"]] = c_raw
        # Push-pull buffer from IN into FA_k (follows IN around 0.5 V)
        e_up, e_dn = tag_to_e[f"fa_up_{k}"], tag_to_e[f"fa_dn_{k}"]
        w[e_up], a[e_up], b[e_up] = 1.0, +6.0, -3.0
        w[e_dn], a[e_dn], b[e_dn] = 1.0, -6.0, +3.0
        # Passive RC link FA_k <-> FB_k
        w[tag_to_e[f"rc_ab_{k}"]] = 0.5
        w[tag_to_e[f"fb_leak_{k}"]] = -6.0  # negligible DC leak
        # Envelope rectifier E_k (activates when FB_k swings above ~0.62 V, relaxes in ~25 ms)
        c[ix[f"E{k}"]] = -4.0  # C ~ 0.04
        e_eu = tag_to_e[f"env_up_{k}"]
        w[e_eu], a[e_eu], b[e_eu] = 1.8, +16.0, -10.5
        w[tag_to_e[f"env_leak_{k}"]] = -0.5

    # Decision nodes H0..H5: random small excitatory/inhibitory init
    for j in range(N_DEC):
        c[ix[f"H{j}"]] = -4.2  # C ~ 0.035
        w[tag_to_e[f"h_leak_{j}"]] = -0.3
        for k in range(N_FILT + 1):
            eu = tag_to_e[f"h_exc_{j}_{k}"]
            ed = tag_to_e[f"h_inh_{j}_{k}"]
            w[eu] = rng.normal(-0.5, 0.5)
            a[eu] = rng.uniform(6.0, 11.0)
            b[eu] = rng.uniform(-4.5, -2.0)
            w[ed] = rng.normal(-1.0, 0.5)
            a[ed] = rng.uniform(6.0, 11.0)
            b[ed] = rng.uniform(-4.5, -2.0)
        for m in range(N_DEC):
            if m != j:
                el = tag_to_e[f"h_lat_{j}_{m}"]
                w[el], a[el], b[el] = -2.0, 8.0, -5.0
        # Zero-load read from W1.A1 starts closed (w = -8)
        ea1 = tag_to_e[f"h_read_a1_{j}"]
        w[ea1], a[ea1], b[ea1] = -8.0, 4.0, -2.0

    # CRITICAL: Closed-at-birth write links into frozen W1 (M1, M2)!
    # w = -30 -> G ~ 9e-14 (literally zero conductance at birth!)
    for e in topo.roles["write_edges"]:
        w[e] = -30.0
        a[e] = 12.0
        b[e] = -7.5

    return dict(w=w, a=a, b=b, c=c, k=k_in)


def initial_grown_states(circ: GrownCircuit, B: int, rng) -> np.ndarray:
    """Initialize W1 nodes just like tasks/waves.py and sensory cluster cleanly at rest."""
    base_topo = build_wave_topology()
    base_circ = Circuit(base_topo)
    v_base = initial_states(base_circ, B, rng)
    v0 = np.zeros((B, circ.topo.n))
    v0[:, :base_topo.n] = v_base
    # Sensory cluster resting state: IN, FA, FB sit at 0.50 V; E and H sit at 0.0 V
    v0[:, circ.topo.roles["IN"]] = 0.5
    for idx in circ.topo.roles["FA"] + circ.topo.roles["FB"]:
        v0[:, idx] = 0.5
    return v0


def verify_birth_identity(topo: Topology, p_birth: dict, w1_npz: Path) -> dict:
    """Step 1 verification: before training, grown 35-node circuit matches standalone W1 bit-near-exact."""
    base_topo = build_wave_topology()
    base_circ = Circuit(base_topo)
    s = np.load(w1_npz)
    p_base = {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}
    grown_circ = GrownCircuit(topo)

    rng = np.random.default_rng(123)
    B = 4
    cmds = [["01", "11", "00", "10"], ["10", "00", "11", "01"], ["01", "01", "10", "10"], ["00", "11", "01", "11"]]
    onsets = [[0.2 + 0.3 * k for k in range(4)] for _ in range(B)]
    ev = make_events(cmds, onsets)
    u2_fn = stream_fn(ev)

    # Also test WITH a loud tone on the new wire at birth — write links are closed so W1 STILL must not budge!
    def u3_fn(t):
        u2 = u2_fn(t)
        tone = np.full((B, 1), np.sin(2.0 * np.pi * 40.0 * t))
        return np.concatenate([u2, tone], axis=-1)

    v0_grown = initial_grown_states(grown_circ, B, rng)
    v0_base = v0_grown[:, :base_topo.n].copy()

    _, traj_base = simulate(base_circ, p_base, v0_base, u2_fn, duration=1.5, dt=0.001, method="exact")
    _, traj_grown = simulate(grown_circ, p_birth, v0_grown, u3_fn, duration=1.5, dt=0.001, method="exact")

    max_diff_all = float(np.max(np.abs(traj_grown[:, :, :base_topo.n] - traj_base)))
    max_diff_out = float(np.max(np.abs(grown_circ.levels(traj_grown) - base_circ.levels(traj_base))))
    passed = max_diff_all < 1e-10
    return dict(
        max_diff_all_w1_nodes_V=max_diff_all,
        max_diff_outputs_V=max_diff_out,
        threshold_V=1e-10,
        passed=bool(passed),
    )


# ---------------------------------------------------------------- PyTorch trainer (FROZEN W1 core)

class DifferentiableGrownCircuit(nn.Module):
    """Differentiable PyTorch mirror of GrownCircuit: W1 core params are frozen buffers; ONLY grown cluster trains."""

    def __init__(self, topo: Topology, p_init: dict):
        super().__init__()
        self.topo = topo
        self.n = topo.n
        self.E = topo.E
        self.n_base = topo.roles["n_base"]
        self.e_base = topo.roles["e_base"]
        self.IN_idx = topo.roles["IN"]
        self.M1_idx = topo.roles["M1"]
        self.M2_idx = topo.roles["M2"]

        M = topo.incidence()
        Mf = torch.tensor(M[: topo.n], dtype=torch.float32)
        Mb = torch.tensor(M[topo.n :], dtype=torch.float32)
        vb = torch.tensor([V_S, 0.0], dtype=torch.float32)
        bdrop = vb @ Mb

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

        # Frozen core buffers
        self.register_buffer("w_core", torch.tensor(p_init["w"][: self.e_base], dtype=torch.float32))
        self.register_buffer("a_core", torch.tensor(p_init["a"][: self.e_base], dtype=torch.float32))
        self.register_buffer("b_core", torch.tensor(p_init["b"][: self.e_base], dtype=torch.float32))
        self.register_buffer("c_core", torch.tensor(p_init["c"][: self.n_base], dtype=torch.float32))
        self.register_buffer("k_core", torch.tensor(p_init["k"][:2], dtype=torch.float32))

        # Trainable grown sensory parameters (un-clamp write edges gently once birth identity is proven!)
        w_new = p_init["w"][self.e_base :].copy()
        a_new = p_init["a"][self.e_base :].copy()
        b_new = p_init["b"][self.e_base :].copy()
        for e in topo.roles["write_edges"]:
            idx = e - self.e_base
            w_new[idx] = 1.0    # G_base ~ 0.73 (strong write when H_j fires!)
            a_new[idx] = 14.0
            b_new[idx] = -7.0   # opens sharply above H ~ 0.50 V, dead shut (<0.001) when H ~ 0 V!
        self.w_new = nn.Parameter(torch.tensor(w_new, dtype=torch.float32))
        self.a_new = nn.Parameter(torch.tensor(a_new, dtype=torch.float32))
        self.b_new = nn.Parameter(torch.tensor(b_new, dtype=torch.float32))
        self.c_new = nn.Parameter(torch.tensor(p_init["c"][self.n_base :], dtype=torch.float32))
        self.k_new = nn.Parameter(torch.tensor(p_init["k"][2:], dtype=torch.float32))

    def _full_params(self):
        w = torch.cat([self.w_core, self.w_new])
        a = torch.cat([self.a_core, self.a_new])
        b = torch.cat([self.b_core, self.b_new])
        c = torch.cat([self.c_core, self.c_new])
        k = torch.cat([self.k_core, self.k_new])
        return w, a, b, c, k

    def export_numpy_params(self) -> dict:
        with torch.no_grad():
            w, a, b, c, k = self._full_params()
            return dict(
                w=w.cpu().numpy().astype(np.float64),
                a=a.cpu().numpy().astype(np.float64),
                b=b.cpu().numpy().astype(np.float64),
                c=c.cpu().numpy().astype(np.float64),
                k=k.cpu().numpy().astype(np.float64),
            )

    def step_exp_midpoint(self, v: torch.Tensor, tone_cur: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Unconditionally stable exponential-midpoint ODE step (handles ultra-fast C=0.0003 cleanly)."""
        w, a, b, c, k = self._full_params()
        C = self.cap_min + (self.cap_max - self.cap_min) * torch.sigmoid(c)
        base = torch.where(self.fixed_mask, self.fixed_g, G_MAX * torch.sigmoid(w))
        k_tone = K_MAX * torch.sigmoid(k[2])

        def _exp_euler(v_state: torch.Tensor, v_gate: torch.Tensor, h: float):
            G = base.unsqueeze(0).expand(v_state.shape[0], -1).clone()
            z = a[self.gated_mask] * v_gate[:, self.gate_nodes] + b[self.gated_mask]
            G[:, self.gated_mask] = G[:, self.gated_mask] * torch.sigmoid(z)
            drops = v_state @ self.Mf + self.bdrop
            net_i = -(G * drops) @ self.Mf.T
            net_i[:, self.IN_idx] = net_i[:, self.IN_idx] + k_tone * tone_cur
            # Diagonal relaxation rate L_ii / C_i >= 0
            diag_L = G @ (self.Mf_abs.T)
            rate = diag_L / C
            z_dt = -rate * h
            # phi(z) = (e^z - 1)/z, safe near 0
            phi = torch.where(z_dt.abs() < 1e-5, 1.0 + 0.5 * z_dt, torch.expm1(z_dt) / torch.where(z_dt.abs() < 1e-5, torch.ones_like(z_dt), z_dt))
            v_next = v_state + h * phi * (net_i / C)
            return v_next, G[:, self.write_edge_idx]

        v_half, _ = _exp_euler(v, v, 0.5 * dt)
        v_next, g_write = _exp_euler(v, v_half, dt)
        return v_next, g_write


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
) -> np.ndarray:
    """Single-wire raised-cosine-windowed AC sine tone burst (zero DC mean!)."""
    out = np.zeros_like(t, dtype=np.float64)
    if cmd is not None:
        s = t - onset
        rise = min(0.015, 0.25 * dur)
        env = np.zeros_like(s)
        r = (s >= 0.0) & (s < rise)
        fl = (s >= rise) & (s < dur - rise)
        fa = (s >= dur - rise) & (s < dur)
        env[r] = 0.5 * (1.0 - np.cos(np.pi * s[r] / rise))
        env[fl] = 1.0
        env[fa] = 0.5 * (1.0 + np.cos(np.pi * (s[fa] - (dur - rise)) / rise))
        freq = TONE_FREQS[cmd] * freq_scale
        out = amp * env * np.sin(2.0 * np.pi * freq * np.maximum(s, 0.0) + phase)
    if noise_std > 0.0 and rng is not None:
        out = out + rng.normal(0.0, noise_std, size=out.shape)
    return out


def train_sensory_cluster(topo: Topology, p_birth: dict, steps: int = 350, batch_size: int = 20, lr: float = 0.04, seed: int = 42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DifferentiableGrownCircuit(topo, p_birth)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    dt = 0.001
    T = 320  # 320 ms: 40 ms quiet -> 120 ms tone -> 160 ms quiet hold
    t_grid = (np.arange(T) + 0.5) * dt
    grown_circ = GrownCircuit(topo)

    # Target shifts on frozen W1's memory nodes (M1, M2) per tone command
    # Matches W1's native command shift magnitude (~0.09 V on M1, ~0.11 V on M2)
    targets = {
        "00": (-0.11, 0.0),
        "01": (+0.11, 0.0),
        "10": (0.0, -0.14),
        "11": (0.0, +0.14),
        None: (0.0, 0.0),
    }

    t0 = time.perf_counter()
    log = []
    print(f"[train] Growing 25-node sensory cluster around FROZEN W1 | steps={steps}, B={batch_size}, lr={lr}", flush=True)

    for step in range(1, steps + 1):
        opt.zero_grad()
        # Balanced batch: 4 copies of each command + 4 pure-silence/noise episodes!
        cmds = [CMD_LIST[i % 4] for i in range(batch_size - 4)] + [None] * 4
        tones = np.zeros((batch_size, T), dtype=np.float32)
        d_m1 = np.zeros(batch_size, dtype=np.float32)
        d_m2 = np.zeros(batch_size, dtype=np.float32)
        quiet_mask = np.ones((batch_size, T), dtype=np.float32)

        h_idx = topo.roles["H_grow"][:4]
        h_target = torch.zeros((batch_size, 4), dtype=torch.float32)
        active_mask = torch.zeros((batch_size, T), dtype=torch.float32)
        active_len = torch.ones((batch_size, 1), dtype=torch.float32)
        for b_idx, cmd in enumerate(cmds):
            onset = float(rng.uniform(0.03, 0.06))
            dur = float(rng.uniform(0.10, 0.14))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.85, 1.15))
            fscale = float(rng.uniform(0.96, 1.04))
            nstd = float(rng.uniform(0.0, 0.08))
            tones[b_idx] = make_tone_burst(cmd, t_grid, onset, dur, phase, amp, fscale, nstd, rng)
            d_m1[b_idx], d_m2[b_idx] = targets[cmd]
            if cmd is not None:
                h_target[b_idx, CMD_LIST.index(cmd)] = 0.85
                a0 = int((onset + 0.35 * dur) / dt)
                a1 = min(T, int((onset + dur) / dt))
                active_mask[b_idx, a0:a1] = 1.0
                active_len[b_idx, 0] = max(1.0, float(a1 - a0))
                # Active window: tone onset -> onset + dur + 60 ms settle
                i0 = int(onset / dt)
                i1 = min(T, int((onset + dur + 0.06) / dt))
                quiet_mask[b_idx, i0:i1] = 0.0

        v0_np = initial_grown_states(grown_circ, batch_size, rng)
        # Keep M1, M2 well inside range during training so +/-0.10 V shifts aren't clipped
        v0_np[:, topo.roles["M1"]] = rng.uniform(0.45, 0.78, batch_size)
        v0_np[:, topo.roles["M2"]] = rng.uniform(0.30, 0.72, batch_size)

        v = torch.tensor(v0_np, dtype=torch.float32)
        m1_start = v[:, topo.roles["M1"]].clone()
        m2_start = v[:, topo.roles["M2"]].clone()
        tones_t = torch.tensor(tones, dtype=torch.float32)
        qmask_t = torch.tensor(quiet_mask, dtype=torch.float32)

        quiet_leak_loss = torch.tensor(0.0)
        h_active_sum = torch.zeros((batch_size, 4), dtype=torch.float32)
        h_quiet_sq = torch.tensor(0.0)
        for s_idx in range(T):
            v, g_wr = model.step_exp_midpoint(v, tones_t[:, s_idx], dt)
            h4 = v[:, h_idx]
            h_active_sum = h_active_sum + h4 * active_mask[:, s_idx : s_idx + 1]
            h_quiet_sq = h_quiet_sq + ((h4 ** 2).mean(dim=-1) * qmask_t[:, s_idx]).mean()
            # Enforce dead-shut write gates during quiet periods (protects 10s holding drift!)
            quiet_leak_loss = quiet_leak_loss + (g_wr.sum(dim=-1) * qmask_t[:, s_idx]).mean()
        quiet_leak_loss = quiet_leak_loss / T
        h_quiet_sq = h_quiet_sq / T
        h_active_mean = h_active_sum / active_len

        got_dm1 = v[:, topo.roles["M1"]] - m1_start
        got_dm2 = v[:, topo.roles["M2"]] - m2_start
        tgt_dm1 = torch.tensor(d_m1, dtype=torch.float32)
        tgt_dm2 = torch.tensor(d_m2, dtype=torch.float32)

        loss_h = F.mse_loss(h_active_mean, h_target) + 2.0 * h_quiet_sq
        loss_shift = F.mse_loss(got_dm1, tgt_dm1) + F.mse_loss(got_dm2, tgt_dm2)
        # Extra penalty on wrong-line crosstalk and silence drift
        loss_cross = (
            ((got_dm2 ** 2) * (tgt_dm2 == 0).float()).mean()
            + ((got_dm1 ** 2) * (tgt_dm1 == 0).float()).mean()
        )
        # Ramp quiet_leak_loss after step 80 so H0..H3 lock onto all 4 frequencies first!
        q_weight = 0.0 if step <= 80 else 10.0 * min(1.0, (step - 80) / 120.0)
        loss = 2.0 * loss_h + 60.0 * loss_shift + 80.0 * loss_cross + q_weight * quiet_leak_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)

        # Cosine LR decay
        prog = (step - 1) / max(1, steps - 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()

        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                # Quick batch accuracy: right sign & > 0.03 V on target line, < 0.015 V on other line
                ok_cnt = 0
                for b_idx, cmd in enumerate(cmds):
                    dm1_v, dm2_v = float(got_dm1[b_idx]), float(got_dm2[b_idx])
                    if cmd is None:
                        ok_cnt += int(abs(dm1_v) < 0.01 and abs(dm2_v) < 0.01)
                    elif cmd in ("00", "01"):
                        sgn = -1.0 if cmd == "00" else +1.0
                        ok_cnt += int(sgn * dm1_v > 0.03 and abs(dm2_v) < 0.015)
                    else:
                        sgn = -1.0 if cmd == "10" else +1.0
                        ok_cnt += int(sgn * dm2_v > 0.03 and abs(dm1_v) < 0.015)
            row = dict(
                step=step,
                loss=round(float(loss.item()), 5),
                shift_rmse=round(float(math.sqrt(loss_shift.item())), 4),
                quiet_g=round(float(quiet_leak_loss.item()), 6),
                batch_acc=round(ok_cnt / batch_size, 3),
                sec=round(time.perf_counter() - t0, 1),
            )
            log.append(row)
            print(
                f"  step {step:3d}/{steps} | loss={row['loss']:.4f} | shift_rmse={row['shift_rmse']:.4f} V "
                f"| quiet_G={row['quiet_g']:.5f} | batch_acc={row['batch_acc']*100:5.1f}% ({row['sec']}s)",
                flush=True,
            )

    return model.export_numpy_params(), log


# ---------------------------------------------------------------- exact_step evaluations

CFG = WaveConfig()
B_RANGE = CFG.b_range
F_RANGE = CFG.f_hi - CFG.f_lo
WIN, SETTLE, SPACING = CFG.win, CFG.settle, CFG.spacing


def features(L, t0, dt):
    s, n = int(round(t0 / dt)), int(round(WIN / dt))
    x1, x2 = L[:, s : s + n, 0], L[:, s : s + n, 1]
    b1, _ = brightness(x1)
    pk1, _ = top_mean(x1)
    lf2, ok2, _ = log_rate(x2, CFG.theta2, dt)
    duty1 = (x1 > 0.5 * pk1[:, None]).mean(1)
    return dict(b1=b1, pk1=pk1, lf2=lf2, ok2=ok2, duty1=duty1)


def score_commands(L, cmds, onsets, dt=0.001):
    rows = []
    for k in range(len(cmds[0])):
        t = np.array([o[k] for o in onsets])
        pre, post = features(L, t[0] - WIN, dt), features(L, t[0] + SETTLE, dt)
        for b in range(L.shape[0]):
            line = 0 if COMMANDS[cmds[b][k]][0] < 0 else 1
            way = COMMANDS[cmds[b][k]][1]
            ok = bool(pre["ok2"][b] and post["ok2"][b])
            db = (post["b1"][b] - pre["b1"][b]) / B_RANGE
            df = (post["lf2"][b] - pre["lf2"][b]) / F_RANGE if ok else np.nan
            dp = post["pk1"][b] - pre["pk1"][b]
            if line == 0:
                at_edge = (way > 0 and pre["b1"][b] > CFG.b_hi) or (way < 0 and pre["b1"][b] < CFG.b_lo)
                move, other = way * db, abs(df) if ok else np.nan
            else:
                at_edge = (way > 0 and pre["lf2"][b] > CFG.f_hi) or (way < 0 and pre["lf2"][b] < CFG.f_lo)
                move, other = (way * df if ok else np.nan), abs(db)
            rows.append(dict(line=line, at_edge=bool(at_edge), waves=ok and pre["b1"][b] > 0.005,
                             move=float(move), other=float(other), peak=float(abs(dp))))
    return rows


def summarise(rows):
    valid = [r for r in rows if not r["at_edge"] and r["waves"]]
    out = dict(n=len(valid))
    for name, sel in (("line1", 0), ("line2", 1)):
        rr = [r for r in valid if r["line"] == sel]
        moves = np.array([r["move"] for r in rr]) if rr else np.array([0.0])
        out[name] = dict(
            n=len(rr),
            direction=float(np.mean(moves >= 0.02)),
            right_way=float(np.mean(moves > 0)),
            median_move_pct=float(np.median(moves) * 100),
        )
    others = np.array([r["other"] for r in valid]) if valid else np.array([0.0])
    out["direction"] = float(np.mean([r["move"] >= 0.02 for r in valid])) if valid else 0.0
    out["right_way"] = float(np.mean([r["move"] > 0 for r in valid])) if valid else 0.0
    out["independence"] = float(np.mean(others <= 0.01)) if valid else 0.0
    out["other_p95_pct"] = float(np.nanpercentile(others, 95) * 100) if valid else 0.0
    out["peak_within_0.01"] = float(np.mean([r["peak"] <= 0.01 for r in valid])) if valid else 0.0
    out["waves_present"] = float(np.mean([r["waves"] for r in rows])) if rows else 0.0
    return out


def eval_tone_stream(
    circ: GrownCircuit,
    p: dict,
    B: int = 24,
    K: int = 4,
    dur_burst: float = 0.12,
    noise_std: float = 0.0,
    detune_max: float = 0.0,
    seed: int = 777,
):
    """Test raw single-wire tone bursts on EXACT modal solver with ZERO (W, D) input."""
    rng = np.random.default_rng(seed)
    cmds = [[str(rng.choice(CMD_LIST)) for _ in range(K)] for _ in range(B)]
    onsets = [[CFG.warm + SPACING * k for k in range(K)] for _ in range(B)]
    duration = CFG.warm + SPACING * K + 0.3
    dt = 0.001
    steps = int(round(duration / dt))
    t_mid = (np.arange(steps) + 0.5) * dt

    tone_arr = np.zeros((B, steps), dtype=np.float64)
    for b in range(B):
        if noise_std > 0:
            tone_arr[b] = rng.normal(0.0, noise_std, size=steps)
        for k in range(K):
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.9, 1.1))
            fs = float(rng.uniform(1.0 - detune_max, 1.0 + detune_max)) if detune_max > 0 else 1.0
            tone_arr[b] += make_tone_burst(cmds[b][k], t_mid, onsets[b][k], dur=dur_burst, phase=ph, amp=amp, freq_scale=fs)

    v = initial_grown_states(circ, B, rng)
    out = np.empty((B, steps + 1, circ.topo.n))
    out[:, 0] = v
    u_zero = np.zeros((B, 2))
    for s_idx in range(steps):
        u = np.concatenate([u_zero, tone_arr[:, s_idx : s_idx + 1]], axis=-1)
        v = exact_step(circ, p, v, u, dt)
        out[:, s_idx + 1] = v
    L = circ.levels(out)
    return summarise(score_commands(L, cmds, onsets, dt=dt))


def eval_w1_nonregression(circ: GrownCircuit, p: dict) -> dict:
    """Run the FULL original 7/7 test_w1_waves.py suite on the old (W, D) command path (tone wire silent)."""
    rng = np.random.default_rng(7)
    report = {}

    def run_wd(cmds, onsets, dur, v0, dt=0.001):
        ev = make_events(cmds, onsets)
        _, traj = simulate(circ, p, v0, stream_fn(ev), dur, dt, method="exact")
        return circ.levels(traj)

    # 1) random commands
    B, K = 24, 6
    cmds = [[str(rng.choice(list(COMMANDS))) for _ in range(K)] for _ in range(B)]
    onsets = [[CFG.warm + SPACING * k for k in range(K)] for _ in range(B)]
    dur = CFG.warm + SPACING * K + 0.3
    L = run_wd(cmds, onsets, dur, initial_grown_states(circ, B, rng))
    report["random"] = summarise(score_commands(L, cmds, onsets))

    # 2) repeats & reversals
    seqs = [["01"] * 3 + ["00"] * 3, ["00"] * 3 + ["01"] * 3, ["11"] * 3 + ["10"] * 3, ["10"] * 3 + ["11"] * 3]
    cmds2 = [s for s in seqs for _ in range(3)]
    onsets2 = [[CFG.warm + SPACING * k for k in range(6)] for _ in cmds2]
    L2 = run_wd(cmds2, onsets2, dur, initial_grown_states(circ, len(cmds2), rng))
    report["repeats_reversals"] = summarise(score_commands(L2, cmds2, onsets2))

    # 3) 10s holding drift
    Bh = 8
    cmds3 = [[str(rng.choice(list(COMMANDS))) for _ in range(3)] for _ in range(Bh)]
    onsets3 = [[CFG.warm + SPACING * k for k in range(3)] for _ in range(Bh)]
    h0 = onsets3[0][-1] + SETTLE
    L3 = run_wd(cmds3, onsets3, h0 + 10.0 + WIN + 0.01, initial_grown_states(circ, Bh, rng))
    a, b = features(L3, h0, 0.001), features(L3, h0 + 10.0, 0.001)
    ok = a["ok2"] & b["ok2"]
    drift_b = np.abs(b["b1"] - a["b1"]) / B_RANGE * 100
    drift_f = np.abs(b["lf2"] - a["lf2"])[ok] / F_RANGE * 100
    drift_p = np.abs(b["pk1"] - a["pk1"])
    report["holding"] = dict(
        brightness_max_pct_per_10s=float(drift_b.max()),
        rate_max_pct_per_10s=float(drift_f.max()) if ok.any() else None,
        peak_max_change=float(drift_p.max()),
        waves_after_10s=float(ok.mean()),
    )

    # 4) continuous state: half-step & DOP853 reference
    Bs = 2
    cmds4 = [["01", "11", "00", "10"], ["10", "01", "01", "11"]]
    onsets4 = [[CFG.warm + SPACING * k for k in range(4)] for _ in range(Bs)]
    dur4 = CFG.warm + SPACING * 4
    v0 = initial_grown_states(circ, Bs, rng)
    La = run_wd(cmds4, onsets4, dur4, v0, dt=0.001)
    Lb = run_wd(cmds4, onsets4, dur4, v0, dt=0.0005)
    times = np.arange(int(round(dur4 / 0.001)) + 1) * 0.001
    ev = make_events(cmds4, onsets4)
    Lr = circ.levels(reference(circ, p, v0, stream_fn(ev), times))
    worst = dict(half_step=dict(b=0.0, f=0.0), reference=dict(b=0.0, f=0.0))
    for k in range(4):
        t0 = onsets4[0][k] + SETTLE
        fa, fb, fr = features(La, t0, 0.001), features(Lb, t0, 0.0005), features(Lr, t0, 0.001)
        for key, other in (("half_step", fb), ("reference", fr)):
            worst[key]["b"] = max(worst[key]["b"], float(np.abs(fa["b1"] - other["b1"]).max() / B_RANGE * 100))
            worst[key]["f"] = max(worst[key]["f"], float(np.abs(fa["lf2"] - other["lf2"]).max() / F_RANGE * 100))
    report["continuous_state"] = dict(reference=reference_method(), worst_pct_of_range=worst)

    r, rr, h, cs = report["random"], report["repeats_reversals"], report["holding"], worst
    report["checks"] = {
        "Direction >= 99%": r["direction"] >= 0.99,
        "Independence >= 95%": r["independence"] >= 0.95,
        "Peak within 0.01 >= 95%": r["peak_within_0.01"] >= 0.95,
        "Waves present 100%": r["waves_present"] >= 1.0 and h["waves_after_10s"] >= 1.0,
        "Holding drift <= 1% / 10s": h["brightness_max_pct_per_10s"] <= 1.0 and (h["rate_max_pct_per_10s"] or 0) <= 1.0,
        "Repeats & reversals >= 97%": rr["direction"] >= 0.97,
        "Continuous state <= 1%": max(cs["half_step"]["b"], cs["half_step"]["f"], cs["reference"]["b"], cs["reference"]["f"]) <= 1.0,
    }
    report["all_7_passed"] = all(report["checks"].values())
    return report


def main():
    w1_npz = CIRCUIT_ROOT / "runs" / "w1_final.npz"
    topo = build_grown_topology()
    p_birth = init_grown_params(topo, w1_npz, seed=42)
    print(f"[topo] Grown circuit: {topo.describe()} (14 frozen W1 + 25 grown sensory nodes)", flush=True)

    # 1. Birth Identity Check
    print("\n[1/4] Birth identity check (closed-at-birth writes, loud tone on new wire)...", flush=True)
    birth = verify_birth_identity(topo, p_birth, w1_npz)
    print(" ", json.dumps(birth, indent=2), flush=True)
    assert birth["passed"], "Birth identity failed!"

    # 2. Train grown sensory cluster (W1 frozen)
    print("\n[2/4] Training grown sensory cluster (W1 100% frozen)...", flush=True)
    p_trained, train_log = train_sensory_cluster(topo, p_birth, steps=400, batch_size=20, lr=0.04, seed=42)

    # 3. Evaluate raw-tone command execution on exact_step (clean + unseen stress tests!)
    print("\n[3/4] Evaluating raw single-wire tone commands on EXACT modal solver...", flush=True)
    grown_circ = GrownCircuit(topo)
    tone_tests = {
        "clean_unseen_phase_120ms": eval_tone_stream(grown_circ, p_trained, B=24, K=4, dur_burst=0.12, noise_std=0.0, detune_max=0.0, seed=1001),
        "unseen_short_80ms": eval_tone_stream(grown_circ, p_trained, B=16, K=4, dur_burst=0.08, noise_std=0.0, detune_max=0.0, seed=1002),
        "unseen_long_180ms": eval_tone_stream(grown_circ, p_trained, B=16, K=4, dur_burst=0.18, noise_std=0.0, detune_max=0.0, seed=1003),
        "unseen_pitch_detune_8pct": eval_tone_stream(grown_circ, p_trained, B=16, K=4, dur_burst=0.12, noise_std=0.0, detune_max=0.08, seed=1004),
        "unseen_noise_0.10": eval_tone_stream(grown_circ, p_trained, B=16, K=4, dur_burst=0.12, noise_std=0.10, detune_max=0.0, seed=1005),
        "unseen_noise_0.25": eval_tone_stream(grown_circ, p_trained, B=16, K=4, dur_burst=0.12, noise_std=0.25, detune_max=0.0, seed=1006),
        "unseen_combined_stress": eval_tone_stream(grown_circ, p_trained, B=16, K=4, dur_burst=0.10, noise_std=0.15, detune_max=0.06, seed=1007),
    }
    for name, res in tone_tests.items():
        print(
            f"  {name:26s} | dir={res['direction']*100:5.1f}% (right_way={res['right_way']*100:5.1f}%) "
            f"| ind={res['independence']*100:5.1f}% | peak={res['peak_within_0.01']*100:5.1f}% | waves={res['waves_present']*100:5.1f}%",
            flush=True,
        )

    # 4. Non-regression on original W1 direct (W, D) path (7/7 checks!)
    print("\n[4/4] Running original W1 7/7 non-regression suite on old (W, D) command path...", flush=True)
    nonreg = eval_w1_nonregression(grown_circ, p_trained)
    for k, ok in nonreg["checks"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}", flush=True)
    print("  holding:", json.dumps(nonreg["holding"]), flush=True)
    print("  continuous_state:", json.dumps(nonreg["continuous_state"]), flush=True)

    out_dir = Path(__file__).parent
    out_json = out_dir / "grow_tone_trial_results.json"
    out_npz = out_dir / "grow_tone_trial_weights.npz"
    np.savez(out_npz, **p_trained)
    out_json.write_text(
        json.dumps(
            dict(
                topology=topo.describe(),
                tone_freqs_hz=TONE_FREQS,
                birth_identity=birth,
                train_log=train_log,
                tone_tests=tone_tests,
                w1_nonregression=nonreg,
            ),
            indent=2,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[done] Saved results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
