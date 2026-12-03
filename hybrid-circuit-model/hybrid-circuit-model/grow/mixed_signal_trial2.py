"""Trial 2: Simultaneous Mixed-Signal Stateful Circuit Experiments (2A + 2B).

Part 2A — Simultaneous Overlap & Collision on Trial 1's 40-node Grown Circuit:
  - Orthogonal overlap: drive direct (W, D) on Line 1 at the EXACT same millisecond as a raw
    tone burst on Line 2 (and vice versa) inside the same shared 40-node conductance ODE.
  - Head-on collision: drive opposite commands on the SAME line via (W, D) and raw tone at the
    exact same millisecond to observe physical tug-of-war / cancellation & untouched-line isolation.

Part 2B — True Mixed-Signal Stateful "Shift Key" Circuit Grown Around Frozen W1 (34 nodes):
  - Frozen W1 core (14 nodes, 42 links from runs/w1_final.npz).
  - Two simultaneous raw wires entering ONE shared stateful conductance circuit:
      * Wire 1 (IN_S): brief Shift/Mode pulses (+1 = latch Shift ON / Line 2; -1 = latch Shift OFF / Line 1)
                       remembered inside a slow gated capacitor node MS across arbitrary silent gaps!
      * Wire 2 (IN_T): ONLY TWO zero-DC equal-amplitude raw tones:
                       25 Hz = DOWN, 110 Hz = UP.
  - True stateful cross-signal binding:
      * MS LOW  (Shift OFF): 25 Hz -> Line 1 DOWN (00), 110 Hz -> Line 1 UP (01)
      * MS HIGH (Shift ON):  25 Hz -> Line 2 DOWN (10), 110 Hz -> Line 2 UP (11)
  - Tests on EXACT modal solver (exact_step) & SciPy DOP853:
      1. Birth identity check (< 1e-10 V) even with loud Shift + Tone signals on both new wires.
      2. Stateful gap memory: Shift pulse followed by 0.5 s silence, then Tone -> right line & way.
      3. Live simultaneous mixing: Shift pulse arriving AT THE SAME TIME as the Tone!
      4. Continuous 6-command streaming with repeated Shift toggles (state never reset!) + noise.
      5. Original W1 7/7 non-regression suite on the old (W, D) path (including <= 1% / 10 s hold!).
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

SCRATCH = Path(__file__).resolve().parent
CIRCUIT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CIRCUIT_ROOT))
sys.path.insert(0, str(SCRATCH))

import grow_tone_trial as t1  # noqa: E402
from model.circuit import FIXED, G_MAX, GATED, K_MAX, LEARNED, V_S, Circuit, Topology  # noqa: E402
from model.update import exact_step, reference, reference_method, simulate  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.streams import COMMANDS, make_events, pulse_shape, stream_fn  # noqa: E402
from tasks.waves import WaveConfig, brightness, initial_states, log_rate, top_mean  # noqa: E402

CFG = WaveConfig()
B_RANGE = CFG.b_range
F_RANGE = CFG.f_hi - CFG.f_lo
WIN, SETTLE, SPACING = CFG.win, CFG.settle, CFG.spacing

SHIFT_TONE_FREQS = {"down": 25.0, "up": 110.0}
N_FILT_2B = 3
N_MIX_2B = 4
N_DEC_2B = 4


# ======================================================================
# PART 2A: Simultaneous Overlap & Collision on Trial 1's 40-Node Circuit
# ======================================================================

def run_part_2a() -> dict:
    print("\n================ PART 2A: Simultaneous Overlap on Trial 1 (40-node circuit) ================", flush=True)
    topo = t1.build_grown_topology()
    circ = t1.GrownCircuit(topo)
    w_npz = SCRATCH / "grow_tone_trial_weights.npz"
    s = np.load(w_npz)
    p = {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}

    dt = 0.001
    rng = np.random.default_rng(2026)

    # 2A-1: Orthogonal overlap (W,D on one line + raw tone on the OTHER line at the EXACT same onset!)
    B = 24
    K = 3
    wd_cmds, tone_cmds = [], []
    for b in range(B):
        wc, tc = [], []
        for k in range(K):
            if (b + k) % 2 == 0:
                wc.append(str(rng.choice(["00", "01"])))   # W,D drives Line 1
                tc.append(str(rng.choice(["10", "11"])))   # Raw tone drives Line 2 simultaneously!
            else:
                wc.append(str(rng.choice(["10", "11"])))   # W,D drives Line 2
                tc.append(str(rng.choice(["00", "01"])))   # Raw tone drives Line 1 simultaneously!
        wd_cmds.append(wc)
        tone_cmds.append(tc)

    onsets = [[CFG.warm + SPACING * k for k in range(K)] for _ in range(B)]
    duration = CFG.warm + SPACING * K + 0.3
    steps = int(round(duration / dt))
    t_mid = (np.arange(steps) + 0.5) * dt

    ev_wd = make_events(wd_cmds, onsets)
    u_wd_fn = stream_fn(ev_wd)
    tone_arr = np.zeros((B, steps), dtype=np.float64)
    for b in range(B):
        for k in range(K):
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            tone_arr[b] += t1.make_tone_burst(tone_cmds[b][k], t_mid, onsets[b][k], dur=0.12, phase=ph)

    v = t1.initial_grown_states(circ, B, rng)
    traj = np.empty((B, steps + 1, topo.n))
    traj[:, 0] = v
    for s_idx in range(steps):
        u2 = u_wd_fn((s_idx + 0.5) * dt)
        u3 = np.concatenate([u2, tone_arr[:, s_idx : s_idx + 1]], axis=-1)
        v = exact_step(circ, p, v, u3, dt)
        traj[:, s_idx + 1] = v
    L = circ.levels(traj)

    valid = 0
    both_right = 0
    both_2pct = 0
    wd_right = 0
    tone_right = 0
    waves_ok = 0
    total = 0
    for k in range(K):
        t0 = onsets[0][k]
        pre, post = t1.features(L, t0 - WIN, dt), t1.features(L, t0 + SETTLE, dt)
        for b in range(B):
            total += 1
            ok = bool(pre["ok2"][b] and post["ok2"][b] and pre["b1"][b] > 0.005)
            if ok:
                waves_ok += 1
            if not ok:
                continue
            db = (post["b1"][b] - pre["b1"][b]) / B_RANGE
            df = (post["lf2"][b] - pre["lf2"][b]) / F_RANGE
            # Determine which command targeted Line 1 and which targeted Line 2
            l_wd = 0 if COMMANDS[wd_cmds[b][k]][0] < 0 else 1
            w_wd = COMMANDS[wd_cmds[b][k]][1]
            w_tn = COMMANDS[tone_cmds[b][k]][1]
            m1_way = w_wd if l_wd == 0 else w_tn
            m2_way = w_tn if l_wd == 0 else w_wd
            edge1 = (m1_way > 0 and pre["b1"][b] > CFG.b_hi) or (m1_way < 0 and pre["b1"][b] < CFG.b_lo)
            edge2 = (m2_way > 0 and pre["lf2"][b] > CFG.f_hi) or (m2_way < 0 and pre["lf2"][b] < CFG.f_lo)
            if edge1 or edge2:
                continue
            valid += 1
            mv_wd = (w_wd * db) if l_wd == 0 else (w_wd * df)
            mv_tn = (w_tn * df) if l_wd == 0 else (w_tn * db)
            wd_right += int(mv_wd > 0)
            tone_right += int(mv_tn > 0)
            both_right += int(mv_wd > 0 and mv_tn > 0)
            both_2pct += int(mv_wd >= 0.02 and mv_tn >= 0.02)

    ortho_res = dict(
        n_valid=valid,
        both_right_way=round(both_right / max(1, valid), 4),
        both_ge_2pct=round(both_2pct / max(1, valid), 4),
        wd_right_way=round(wd_right / max(1, valid), 4),
        tone_right_way=round(tone_right / max(1, valid), 4),
        waves_present=round(waves_ok / max(1, total), 4),
    )
    print("  [2A-1 Orthogonal Simultaneous Overlap]", json.dumps(ortho_res), flush=True)

    # 2A-2: Head-on collision (SAME line, OPPOSITE directions at exact same onset!)
    Bc = 16
    wd_c = [[str(rng.choice(["01", "00", "11", "10"]))] for _ in range(Bc)]
    opp = {"00": "01", "01": "00", "10": "11", "11": "10"}
    tn_c = [[opp[wd_c[b][0]]] for b in range(Bc)]
    on_c = [[CFG.warm] for _ in range(Bc)]
    dur_c = CFG.warm + SPACING + 0.2
    st_c = int(round(dur_c / dt))
    tm_c = (np.arange(st_c) + 0.5) * dt
    u_wd_c = stream_fn(make_events(wd_c, on_c))
    tn_arr_c = np.zeros((Bc, st_c))
    for b in range(Bc):
        tn_arr_c[b] = t1.make_tone_burst(tn_c[b][0], tm_c, on_c[b][0], dur=0.12, phase=float(rng.uniform(0, 2 * np.pi)))

    v = t1.initial_grown_states(circ, Bc, rng)
    tr_c = np.empty((Bc, st_c + 1, topo.n))
    tr_c[:, 0] = v
    for s_idx in range(st_c):
        u2 = u_wd_c((s_idx + 0.5) * dt)
        v = exact_step(circ, p, v, np.concatenate([u2, tn_arr_c[:, s_idx : s_idx + 1]], axis=-1), dt)
        tr_c[:, s_idx + 1] = v
    Lc = circ.levels(tr_c)
    pre, post = t1.features(Lc, CFG.warm - WIN, dt), t1.features(Lc, CFG.warm + SETTLE, dt)
    wd_wins = tone_wins = cancels = 0
    other_moves = []
    target_moves = []
    for b in range(Bc):
        db = (post["b1"][b] - pre["b1"][b]) / B_RANGE
        df = (post["lf2"][b] - pre["lf2"][b]) / F_RANGE
        l_wd = 0 if COMMANDS[wd_c[b][0]][0] < 0 else 1
        w_wd = COMMANDS[wd_c[b][0]][1]
        mv_signed = (w_wd * db) if l_wd == 0 else (w_wd * df)  # >0 means W,D won; <0 means tone won
        other_mv = abs(df) if l_wd == 0 else abs(db)
        target_moves.append(float(mv_signed * 100))
        other_moves.append(float(other_mv * 100))
        if abs(mv_signed) < 0.02:
            cancels += 1
        elif mv_signed > 0:
            wd_wins += 1
        else:
            tone_wins += 1

    coll_res = dict(
        n=Bc,
        wd_won_ge_2pct=wd_wins,
        tone_won_ge_2pct=tone_wins,
        cancelled_within_2pct=cancels,
        median_signed_move_pct_toward_wd=round(float(np.median(target_moves)), 2),
        untouched_other_line_max_pct=round(float(np.max(other_moves)), 3),
        waves_present=round(float(np.mean(pre["ok2"] & post["ok2"])), 4),
    )
    print("  [2A-2 Head-On Opposite Collision]    ", json.dumps(coll_res), flush=True)
    return dict(orthogonal_overlap=ortho_res, head_on_collision=coll_res)


# ======================================================================
# PART 2B: Mixed-Signal Stateful "Shift Key" Circuit Grown Around W1
# ======================================================================

class ShiftToneCircuit(Circuit):
    """Exact Circuit subclass with 4 input channels: (W, D, shift_wire, tone_wire)."""

    def __init__(self, topo: Topology):
        super().__init__(topo)
        self.IN_S = topo.roles["IN_S"]
        self.IN_T = topo.roles["IN_T"]

    def injected(self, p, u):
        I = np.zeros(u.shape[:-1] + (self.topo.n,))
        k = self.input_gain(p)
        I[..., self.W] = k[0] * u[..., 0]
        I[..., self.D] = k[1] * u[..., 1]
        if u.shape[-1] >= 3:
            I[..., self.IN_S] = k[2] * u[..., 2]
        if u.shape[-1] >= 4:
            I[..., self.IN_T] = k[3] * u[..., 3]
        return I


def build_shift_tone_topology() -> Topology:
    """14 frozen W1 nodes + 21 grown mixed-signal stateful nodes = 35 nodes total."""
    base = build_wave_topology()
    n_base, e_base = base.n, base.E

    new_names = (
        ["IN_S", "MS", "IN_T", "E_IN"]
        + [f"FA{i}" for i in range(N_FILT_2B)]
        + [f"FB{i}" for i in range(N_FILT_2B)]
        + [f"E{i}" for i in range(N_FILT_2B)]
        + [f"P{i}" for i in range(N_MIX_2B)]
        + [f"H{i}" for i in range(N_DEC_2B)]
    )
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

    IN_S, MS, IN_T, E_IN = ix["IN_S"], ix["MS"], ix["IN_T"], ix["E_IN"]

    # 1. Shift wire input IN_S (centered at 0.5 V) -> Slow Shift Memory Capacitor MS
    add(SRC, IN_S, FIXED, fixed_g=1.0, tag="ins_bias_up")
    add(IN_S, GND, FIXED, fixed_g=1.0, tag="ins_bias_dn")
    # Gated latch onto MS: IN_S > 0.75 charges MS -> 1; IN_S < 0.25 drains MS -> 0; at 0.5 V both shut!
    add(SRC, MS, GATED, IN_S, tag="ms_set_up")
    add(MS, GND, GATED, IN_S, tag="ms_reset_dn")
    add(MS, GND, LEARNED, tag="ms_leak")

    # 2. Raw 2-tone wire input IN_T (centered at 0.5 V) + broadband rectifier + 3-channel 2-stage RC bank
    add(SRC, IN_T, FIXED, fixed_g=1.0, tag="int_bias_up")
    add(IN_T, GND, FIXED, fixed_g=1.0, tag="int_bias_dn")
    add(SRC, E_IN, GATED, IN_T, tag="ein_up")
    add(E_IN, GND, LEARNED, tag="ein_leak")

    for k in range(N_FILT_2B):
        fa, fb, ek = ix[f"FA{k}"], ix[f"FB{k}"], ix[f"E{k}"]
        add(SRC, fa, GATED, IN_T, tag=f"fa_up_{k}")
        add(fa, GND, GATED, IN_T, tag=f"fa_dn_{k}")
        add(fa, fb, LEARNED, tag=f"rc_ab_{k}")
        add(fb, GND, LEARNED, tag=f"fb_leak_{k}")
        add(SRC, ek, GATED, fb, tag=f"env_up_{k}")
        add(ek, GND, LEARNED, tag=f"env_leak_{k}")

    # 3. Shared Stateful Mixing Pool P0..P3: mixes BOTH tone envelopes AND Shift memory MS!
    all_env = [E_IN] + [ix[f"E{k}"] for k in range(N_FILT_2B)]
    for m in range(N_MIX_2B):
        pm = ix[f"P{m}"]
        add(pm, GND, LEARNED, tag=f"p_leak_{m}")
        for k, ek in enumerate(all_env):
            add(SRC, pm, GATED, ek, tag=f"p_exc_e_{m}_{k}")
            add(pm, GND, GATED, ek, tag=f"p_inh_e_{m}_{k}")
        # Direct stateful mixing from Shift capacitor MS!
        add(SRC, pm, GATED, MS, tag=f"p_exc_ms_{m}")
        add(pm, GND, GATED, MS, tag=f"p_inh_ms_{m}")

    # 4. Context-Gated Decision Layer H0..H3 (mixes P0..P3, envelopes, and MS via transistor gates!)
    for j in range(N_DEC_2B):
        hj = ix[f"H{j}"]
        add(hj, GND, LEARNED, tag=f"h_leak_{j}")
        for m in range(N_MIX_2B):
            pm = ix[f"P{m}"]
            add(SRC, hj, GATED, pm, tag=f"h_exc_p_{j}_{m}")
            add(hj, GND, GATED, pm, tag=f"h_inh_p_{j}_{m}")
        for k, ek in enumerate(all_env):
            add(SRC, hj, GATED, ek, tag=f"h_exc_e_{j}_{k}")
            add(hj, GND, GATED, ek, tag=f"h_inh_e_{j}_{k}")
        # Direct Shift gating onto H_j (enables clean multiplicative AND: tone AND shift / tone AND !shift!)
        add(SRC, hj, GATED, MS, tag=f"h_exc_ms_{j}")
        add(hj, GND, GATED, MS, tag=f"h_inh_ms_{j}")
        # Lateral inhibition among H0..H3
        for other in range(N_DEC_2B):
            if other != j:
                add(hj, GND, GATED, ix[f"H{other}"], tag=f"h_lat_{j}_{other}")

    # 5. Closed-at-birth writes onto frozen W1's memory nodes (M1, M2)
    #    3 parallel gated links per channel with steep off-state cutoff (for <= 0.7% / 10s holding drift!)
    write_edges = []
    for j, (target_nm, rail, tag_s) in enumerate((
        ("M1", GND, "wr_m1_dn"),
        ("M1", SRC, "wr_m1_up"),
        ("M2", GND, "wr_m2_dn"),
        ("M2", SRC, "wr_m2_up"),
    )):
        hj = ix[f"H{j}"]
        for rep in range(3):
            write_edges.append(len(rows))
            if rail == SRC:
                add(SRC, ix[target_nm], GATED, hj, tag=f"{tag_s}_r{rep}")
            else:
                add(ix[target_nm], GND, GATED, hj, tag=f"{tag_s}_r{rep}")

    cap_min = np.full(n, 0.0005)
    cap_min[:n_base] = np.broadcast_to(base.cap_min, (n_base,))
    cap_min[IN_S] = 0.002
    cap_min[MS] = 0.10
    cap_min[IN_T] = 0.0002
    cap_min[E_IN] = 0.005
    for k in range(N_FILT_2B):
        cap_min[ix[f"FA{k}"]] = 0.0003
        cap_min[ix[f"FB{k}"]] = 0.0003
        cap_min[ix[f"E{k}"]] = 0.005
    for m in range(N_MIX_2B):
        cap_min[ix[f"P{m}"]] = 0.008
    for j in range(N_DEC_2B):
        cap_min[ix[f"H{j}"]] = 0.008

    roles = dict(base.roles)
    roles.update(
        IN_S=IN_S, MS=MS, IN_T=IN_T, E_IN=E_IN,
        FA=[ix[f"FA{k}"] for k in range(N_FILT_2B)],
        FB=[ix[f"FB{k}"] for k in range(N_FILT_2B)],
        E=[ix[f"E{k}"] for k in range(N_FILT_2B)],
        P=[ix[f"P{m}"] for m in range(N_MIX_2B)],
        H_dec=[ix[f"H{j}"] for j in range(N_DEC_2B)],
        n_base=n_base, e_base=e_base, write_edges=write_edges,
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


def init_shift_tone_params(topo: Topology, w1_npz: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    s = np.load(w1_npz)
    n_base, e_base = topo.roles["n_base"], topo.roles["e_base"]
    E, n = topo.E, topo.n

    w = np.full(E, -2.0)
    a = np.zeros(E)
    b = np.zeros(E)
    c = np.full(n, -2.0)
    k_in = np.zeros(4)

    w[:e_base], a[:e_base], b[:e_base], c[:n_base], k_in[:2] = s["w"], s["a"], s["b"], s["c"], s["k"]
    k_in[2] = 0.5  # IN_S gain (~1.25 -> +/-1 pulse swings IN_S to ~0.0 / 1.0 V)
    k_in[3] = 0.5  # IN_T gain

    tg = {name: i for i, name in enumerate(topo.tags)}
    ix = {nm: i for i, nm in enumerate(topo.names)}

    # Shift latch MS: high-threshold bidirectional latch (0.5 V quiet = dead shut!)
    c[ix["IN_S"]] = -6.0
    c[ix["MS"]] = -2.2  # C ~ 0.29 (switches cleanly in 80 ms pulse, holds steady for seconds!)
    w[tg["ms_set_up"]], a[tg["ms_set_up"]], b[tg["ms_set_up"]] = 2.0, +24.0, -19.0   # opens > 0.79 V
    w[tg["ms_reset_dn"]], a[tg["ms_reset_dn"]], b[tg["ms_reset_dn"]] = 2.0, -24.0, +5.0  # opens < 0.21 V
    w[tg["ms_leak"]] = -14.0  # near-zero leak -> holds Shift state cleanly!

    # Tone input + 3-channel RC bank spanning 25 Hz vs 110 Hz
    c[ix["IN_T"]] = -8.0
    c[ix["E_IN"]] = -4.2
    w[tg["ein_up"]], a[tg["ein_up"]], b[tg["ein_up"]] = 1.8, +14.0, -9.5
    w[tg["ein_leak"]] = -0.5

    target_caps = [0.0008, 0.0025, 0.0075]
    for k in range(N_FILT_2B):
        cmin = float(topo.cap_min[ix[f"FA{k}"]])
        frac = np.clip((target_caps[k] - cmin) / (topo.cap_max - cmin), 1e-4, 1.0 - 1e-4)
        c_raw = float(np.log(frac / (1.0 - frac)))
        c[ix[f"FA{k}"]] = c_raw
        c[ix[f"FB{k}"]] = c_raw
        w[tg[f"fa_up_{k}"]], a[tg[f"fa_up_{k}"]], b[tg[f"fa_up_{k}"]] = 1.0, +6.0, -3.0
        w[tg[f"fa_dn_{k}"]], a[tg[f"fa_dn_{k}"]], b[tg[f"fa_dn_{k}"]] = 1.0, -6.0, +3.0
        w[tg[f"rc_ab_{k}"]] = 0.5
        w[tg[f"fb_leak_{k}"]] = -6.0
        c[ix[f"E{k}"]] = -4.0
        w[tg[f"env_up_{k}"]], a[tg[f"env_up_{k}"]], b[tg[f"env_up_{k}"]] = 1.8, +16.0, -10.5
        w[tg[f"env_leak_{k}"]] = -0.5

    # Mixing pool P0..P3 & Decision nodes H0..H3
    for m in range(N_MIX_2B):
        c[ix[f"P{m}"]] = -4.2
        w[tg[f"p_leak_{m}"]] = -0.3
        for k in range(N_FILT_2B + 1):
            for pref in ("p_exc_e", "p_inh_e"):
                e = tg[f"{pref}_{m}_{k}"]
                w[e], a[e], b[e] = rng.normal(-0.8, 0.5), rng.uniform(5.0, 10.0), rng.uniform(-4.5, -2.0)
        for pref in ("p_exc_ms", "p_inh_ms"):
            e = tg[f"{pref}_{m}"]
            w[e], a[e], b[e] = rng.normal(-1.0, 0.5), rng.choice([-8.0, 8.0]), rng.uniform(-4.0, 4.0)

    for j in range(N_DEC_2B):
        c[ix[f"H{j}"]] = -4.2
        w[tg[f"h_leak_{j}"]] = -0.2
        for m in range(N_MIX_2B):
            for pref in ("h_exc_p", "h_inh_p"):
                e = tg[f"{pref}_{j}_{m}"]
                w[e], a[e], b[e] = rng.normal(-0.8, 0.5), rng.uniform(5.0, 10.0), rng.uniform(-4.5, -2.0)
        for k in range(N_FILT_2B + 1):
            for pref in ("h_exc_e", "h_inh_e"):
                e = tg[f"{pref}_{j}_{k}"]
                w[e], a[e], b[e] = rng.normal(-0.8, 0.5), rng.uniform(5.0, 10.0), rng.uniform(-4.5, -2.0)
        # Hint initial polarity on MS inhibition so H0,H1 inhibit when MS high and H2,H3 inhibit when MS low (all learned!)
        e_ms_ex, e_ms_in = tg[f"h_exc_ms_{j}"], tg[f"h_inh_ms_{j}"]
        w[e_ms_ex], a[e_ms_ex], b[e_ms_ex] = -2.0, 6.0, -3.0
        if j < 2:
            w[e_ms_in], a[e_ms_in], b[e_ms_in] = 1.0, +12.0, -6.0   # inhibited when MS is HIGH (Shift ON)
        else:
            w[e_ms_in], a[e_ms_in], b[e_ms_in] = 1.0, -12.0, +6.0   # inhibited when MS is LOW  (Shift OFF)
        for other in range(N_DEC_2B):
            if other != j:
                el = tg[f"h_lat_{j}_{other}"]
                w[el], a[el], b[el] = -1.5, 8.0, -5.0

    # Closed-at-birth writes onto frozen W1 (M1, M2): w = -30 -> G ~ 9e-14
    for e in topo.roles["write_edges"]:
        w[e] = -30.0
        a[e] = 20.0
        b[e] = -12.0

    return dict(w=w, a=a, b=b, c=c, k=k_in)


def initial_shift_states(circ: ShiftToneCircuit, B: int, rng, shift_init: np.ndarray | None = None) -> np.ndarray:
    base_topo = build_wave_topology()
    base_circ = Circuit(base_topo)
    v0 = np.zeros((B, circ.topo.n))
    v0[:, : base_topo.n] = initial_states(base_circ, B, rng)
    v0[:, circ.topo.roles["IN_S"]] = 0.5
    v0[:, circ.topo.roles["IN_T"]] = 0.5
    for idx in circ.topo.roles["FA"] + circ.topo.roles["FB"]:
        v0[:, idx] = 0.5
    if shift_init is not None:
        v0[:, circ.topo.roles["MS"]] = shift_init
    else:
        v0[:, circ.topo.roles["MS"]] = 0.05  # default Shift OFF
    return v0


def verify_2b_birth_identity(topo: Topology, p_birth: dict, w1_npz: Path) -> dict:
    base_topo = build_wave_topology()
    base_circ = Circuit(base_topo)
    s = np.load(w1_npz)
    p_base = {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}
    circ = ShiftToneCircuit(topo)

    rng = np.random.default_rng(321)
    B = 4
    cmds = [["01", "11", "00", "10"], ["10", "00", "11", "01"], ["01", "01", "10", "10"], ["00", "11", "01", "11"]]
    onsets = [[0.2 + 0.3 * k for k in range(4)] for _ in range(B)]
    u2_fn = stream_fn(make_events(cmds, onsets))

    def u4_fn(t):
        u2 = u2_fn(t)
        sh = np.full((B, 1), 1.0 if 0.1 < t < 0.3 else (-1.0 if 0.6 < t < 0.8 else 0.0))
        tn = np.full((B, 1), np.sin(2.0 * np.pi * 110.0 * t))
        return np.concatenate([u2, sh, tn], axis=-1)

    v0 = initial_shift_states(circ, B, rng)
    _, tr_b = simulate(base_circ, p_base, v0[:, : base_topo.n].copy(), u2_fn, 1.5, 0.001, method="exact")
    _, tr_g = simulate(circ, p_birth, v0, u4_fn, 1.5, 0.001, method="exact")
    diff = float(np.max(np.abs(tr_g[:, :, : base_topo.n] - tr_b)))
    return dict(max_diff_all_w1_nodes_V=diff, threshold_V=1e-10, passed=bool(diff < 1e-10))


def make_2b_tone(which: str | None, t: np.ndarray, onset: float, dur: float = 0.12, phase: float = 0.0, amp: float = 1.0, fscale: float = 1.0, noise_std: float = 0.0, rng=None):
    out = np.zeros_like(t, dtype=np.float64)
    if which is not None:
        s = t - onset
        rise = min(0.015, 0.25 * dur)
        env = np.zeros_like(s)
        r = (s >= 0.0) & (s < rise)
        fl = (s >= rise) & (s < dur - rise)
        fa = (s >= dur - rise) & (s < dur)
        env[r] = 0.5 * (1.0 - np.cos(np.pi * s[r] / rise))
        env[fl] = 1.0
        env[fa] = 0.5 * (1.0 + np.cos(np.pi * (s[fa] - (dur - rise)) / rise))
        out = amp * env * np.sin(2.0 * np.pi * SHIFT_TONE_FREQS[which] * fscale * np.maximum(s, 0.0) + phase)
    if noise_std > 0 and rng is not None:
        out = out + rng.normal(0.0, noise_std, size=out.shape)
    return out


class DiffShiftToneCircuit(nn.Module):
    def __init__(self, topo: Topology, p_init: dict):
        super().__init__()
        self.topo = topo
        self.n_base = topo.roles["n_base"]
        self.e_base = topo.roles["e_base"]
        self.IN_S = topo.roles["IN_S"]
        self.IN_T = topo.roles["IN_T"]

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

        w_new = p_init["w"][self.e_base :].copy()
        a_new = p_init["a"][self.e_base :].copy()
        b_new = p_init["b"][self.e_base :].copy()
        # Steeper transistor cutoff on write links: wide open at H~0.85, ULTRA-LOW leakage (<3e-5) at H~0!
        for e in topo.roles["write_edges"]:
            idx = e - self.e_base
            w_new[idx] = 1.2
            a_new[idx] = 20.0
            b_new[idx] = -11.0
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

    def export_numpy(self) -> dict:
        with torch.no_grad():
            w, a, b, c, k = self._full()
            return dict(
                w=w.cpu().numpy().astype(np.float64),
                a=a.cpu().numpy().astype(np.float64),
                b=b.cpu().numpy().astype(np.float64),
                c=c.cpu().numpy().astype(np.float64),
                k=k.cpu().numpy().astype(np.float64),
            )

    def step_exp_midpoint(self, v: torch.Tensor, shift_cur: torch.Tensor, tone_cur: torch.Tensor, dt: float):
        w, a, b, c, k = self._full()
        C = self.cap_min + (self.cap_max - self.cap_min) * torch.sigmoid(c)
        base = torch.where(self.fixed_mask, self.fixed_g, G_MAX * torch.sigmoid(w))
        ks = K_MAX * torch.sigmoid(k[2])
        kt = K_MAX * torch.sigmoid(k[3])

        def _exp_euler(vs, vg, h):
            G = base.unsqueeze(0).expand(vs.shape[0], -1).clone()
            z = a[self.gated_mask] * vg[:, self.gate_nodes] + b[self.gated_mask]
            G[:, self.gated_mask] = G[:, self.gated_mask] * torch.sigmoid(z)
            drops = vs @ self.Mf + self.bdrop
            net_i = -(G * drops) @ self.Mf.T
            net_i[:, self.IN_S] = net_i[:, self.IN_S] + ks * shift_cur
            net_i[:, self.IN_T] = net_i[:, self.IN_T] + kt * tone_cur
            diag_L = G @ self.Mf_abs.T
            z_dt = -(diag_L / C) * h
            phi = torch.where(z_dt.abs() < 1e-5, 1.0 + 0.5 * z_dt, torch.expm1(z_dt) / torch.where(z_dt.abs() < 1e-5, torch.ones_like(z_dt), z_dt))
            return vs + h * phi * (net_i / C), G[:, self.write_edge_idx]

        vh, _ = _exp_euler(v, v, 0.5 * dt)
        return _exp_euler(v, vh, dt)


def train_2b(topo: Topology, p_birth: dict, steps: int = 300, batch_size: int = 20, lr: float = 0.04, seed: int = 42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DiffShiftToneCircuit(topo, p_birth)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    circ = ShiftToneCircuit(topo)

    dt = 0.001
    T = 360  # 360 ms window: Shift pulse (optional/before/simultaneous) + Tone burst + hold
    t_grid = (np.arange(T) + 0.5) * dt
    h_idx = topo.roles["H_dec"]

    # 5 episode types in every batch: (shift=0, down)->00, (shift=0, up)->01, (shift=1, down)->10, (shift=1, up)->11, silence/shift-only->none
    combos = [(0, "down", "00"), (0, "up", "01"), (1, "down", "10"), (1, "up", "11"), (0, None, None)]
    targets = {"00": (-0.11, 0.0), "01": (+0.11, 0.0), "10": (0.0, -0.14), "11": (0.0, +0.14), None: (0.0, 0.0)}
    cmd_to_h = {"00": 0, "01": 1, "10": 2, "11": 3}

    t0 = time.perf_counter()
    log = []
    print(f"[train 2B] Growing 21-node mixed-signal Shift+Tone cluster around FROZEN W1 | steps={steps}, B={batch_size}", flush=True)

    for step in range(1, steps + 1):
        opt.zero_grad()
        sh_arr = np.zeros((batch_size, T), dtype=np.float32)
        tn_arr = np.zeros((batch_size, T), dtype=np.float32)
        d_m1 = np.zeros(batch_size, dtype=np.float32)
        d_m2 = np.zeros(batch_size, dtype=np.float32)
        qmask = np.ones((batch_size, T), dtype=np.float32)
        amask = np.zeros((batch_size, T), dtype=np.float32)
        alen = torch.ones((batch_size, 1), dtype=torch.float32)
        htgt = torch.zeros((batch_size, 4), dtype=torch.float32)
        ms_init = np.zeros(batch_size, dtype=np.float64)
        ms_final_tgt = np.zeros(batch_size, dtype=np.float32)
        batch_cmds = []

        for b_idx in range(batch_size):
            sh_state, tone_w, cmd = combos[b_idx % 5]
            if b_idx % 5 == 4:
                sh_state = int(rng.integers(0, 2))  # test BOTH Shift ON and Shift OFF during silence!
            batch_cmds.append(cmd)
            ms_final_tgt[b_idx] = 0.90 if sh_state == 1 else 0.08

            # Half the time: MS already latched from earlier; half the time: live Shift pulse toggles MS right now!
            mode_timing = int(rng.integers(0, 3))
            if mode_timing == 0:
                # Already remembered in MS (silent Wire 1)
                ms_init[b_idx] = rng.uniform(0.82, 0.95) if sh_state == 1 else rng.uniform(0.02, 0.15)
                t_on = float(rng.uniform(0.05, 0.10))
            elif mode_timing == 1:
                # Opposite initial state -> Shift pulse fires BEFORE tone (stateful latch + gap!)
                ms_init[b_idx] = rng.uniform(0.02, 0.15) if sh_state == 1 else rng.uniform(0.82, 0.95)
                s_on = float(rng.uniform(0.01, 0.03))
                sgn = +1.0 if sh_state == 1 else -1.0
                sh_arr[b_idx] = sgn * pulse_shape(t_grid - s_on)
                t_on = s_on + float(rng.uniform(0.12, 0.16))
            else:
                # Shift pulse arrives OVERLAPPING with start of tone!
                ms_init[b_idx] = rng.uniform(0.02, 0.15) if sh_state == 1 else rng.uniform(0.82, 0.95)
                s_on = float(rng.uniform(0.02, 0.04))
                sgn = +1.0 if sh_state == 1 else -1.0
                sh_arr[b_idx] = sgn * pulse_shape(t_grid - s_on)
                t_on = s_on + float(rng.uniform(0.05, 0.08))

            dur = float(rng.uniform(0.10, 0.13))
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.88, 1.12))
            fs = float(rng.uniform(0.96, 1.04))
            nstd = float(rng.uniform(0.0, 0.08))
            tn_arr[b_idx] = make_2b_tone(tone_w, t_grid, t_on, dur, ph, amp, fs, nstd, rng)
            d_m1[b_idx], d_m2[b_idx] = targets[cmd]
            if cmd is not None:
                htgt[b_idx, cmd_to_h[cmd]] = 0.85
                a0 = int((t_on + 0.40 * dur) / dt)
                a1 = min(T, int((t_on + dur) / dt))
                amask[b_idx, a0:a1] = 1.0
                alen[b_idx, 0] = max(1.0, float(a1 - a0))
                qmask[b_idx, int(t_on / dt) : min(T, int((t_on + dur + 0.06) / dt))] = 0.0

        v0_np = initial_shift_states(circ, batch_size, rng, shift_init=ms_init)
        v0_np[:, topo.roles["M1"]] = rng.uniform(0.45, 0.78, batch_size)
        v0_np[:, topo.roles["M2"]] = rng.uniform(0.30, 0.72, batch_size)
        v = torch.tensor(v0_np, dtype=torch.float32)
        m10, m20 = v[:, topo.roles["M1"]].clone(), v[:, topo.roles["M2"]].clone()
        sh_t = torch.tensor(sh_arr, dtype=torch.float32)
        tn_t = torch.tensor(tn_arr, dtype=torch.float32)
        qm_t = torch.tensor(qmask, dtype=torch.float32)
        am_t = torch.tensor(amask, dtype=torch.float32)

        h_sum = torch.zeros((batch_size, 4), dtype=torch.float32)
        h_q = torch.tensor(0.0)
        g_q = torch.tensor(0.0)
        for s_idx in range(T):
            v, g_wr = model.step_exp_midpoint(v, sh_t[:, s_idx], tn_t[:, s_idx], dt)
            h4 = v[:, h_idx]
            h_sum = h_sum + h4 * am_t[:, s_idx : s_idx + 1]
            h_q = h_q + ((h4 ** 2).mean(dim=-1) * qm_t[:, s_idx]).mean()
            g_q = g_q + (g_wr.sum(dim=-1) * qm_t[:, s_idx]).mean()
        h_q = h_q / T
        g_q = g_q / T
        h_act = h_sum / alen

        got_dm1 = v[:, topo.roles["M1"]] - m10
        got_dm2 = v[:, topo.roles["M2"]] - m20
        t_dm1 = torch.tensor(d_m1, dtype=torch.float32)
        t_dm2 = torch.tensor(d_m2, dtype=torch.float32)

        loss_h = F.mse_loss(h_act, htgt) + 3.0 * h_q
        loss_shift = F.mse_loss(got_dm1, t_dm1) + F.mse_loss(got_dm2, t_dm2)
        loss_cross = ((got_dm2 ** 2) * (t_dm2 == 0).float()).mean() + ((got_dm1 ** 2) * (t_dm1 == 0).float()).mean()
        loss_ms = F.mse_loss(v[:, topo.roles["MS"]], torch.tensor(ms_final_tgt, dtype=torch.float32))

        # Strong quiet_G penalty after step 60 keeps 10 s holding drift well below 1.0%!
        qw = 0.0 if step <= 60 else 40.0 * min(1.0, (step - 60) / 100.0)
        loss = 2.5 * loss_h + 60.0 * loss_shift + 80.0 * loss_cross + 1.0 * loss_ms + qw * g_q
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)

        prog = (step - 1) / max(1, steps - 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()

        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                ok_c = 0
                for b_idx, cmd in enumerate(batch_cmds):
                    dm1v, dm2v = float(got_dm1[b_idx]), float(got_dm2[b_idx])
                    if cmd is None:
                        ok_c += int(abs(dm1v) < 0.01 and abs(dm2v) < 0.01)
                    elif cmd in ("00", "01"):
                        sgn = -1.0 if cmd == "00" else +1.0
                        ok_c += int(sgn * dm1v > 0.03 and abs(dm2v) < 0.015)
                    else:
                        sgn = -1.0 if cmd == "10" else +1.0
                        ok_c += int(sgn * dm2v > 0.03 and abs(dm1v) < 0.015)
            row = dict(
                step=step,
                loss=round(float(loss.item()), 4),
                shift_rmse=round(float(math.sqrt(loss_shift.item())), 4),
                quiet_g=round(float(g_q.item()), 6),
                batch_acc=round(ok_c / batch_size, 3),
                sec=round(time.perf_counter() - t0, 1),
            )
            log.append(row)
            print(
                f"  step {step:3d}/{steps} | loss={row['loss']:.4f} | shift_rmse={row['shift_rmse']:.4f} V "
                f"| quiet_G={row['quiet_g']:.6f} | batch_acc={row['batch_acc']*100:5.1f}% ({row['sec']}s)",
                flush=True,
            )

    return model.export_numpy(), log


def eval_2b_stream(circ: ShiftToneCircuit, p: dict, mode: str = "gap", noise_std: float = 0.0, B: int = 20, K: int = 6, seed: int = 500):
    """Test continuous 6-command streaming (NO state reset!) where Shift toggles ON/OFF dynamically.

    mode == 'gap':      Shift pulse happens 0.35 s BEFORE the tone (stateful memory across silence!).
    mode == 'overlap':  Shift pulse overlaps directly with the tone onset (live simultaneous mixing!).
    """
    rng = np.random.default_rng(seed)
    dt = 0.001
    # Each step k: pick random Shift state (0 or 1) and random tone ('down' or 'up')
    # Only send a Shift pulse when Shift actually CHANGES (proving MS remembers Shift across multiple tones!)
    cmds = []
    shift_events = [[] for _ in range(B)]
    tone_events = [[] for _ in range(B)]
    onsets = [[CFG.warm + SPACING * k for k in range(K)] for _ in range(B)]
    for b in range(B):
        cur_sh = 0  # initial MS = 0 (Shift OFF)
        c_row = []
        for k in range(K):
            want_sh = int(rng.integers(0, 2))
            want_tn = str(rng.choice(["down", "up"]))
            if want_sh != cur_sh:
                sgn = +1.0 if want_sh == 1 else -1.0
                s_time = (onsets[b][k] - 0.30) if mode == "gap" else (onsets[b][k] - 0.04)
                shift_events[b].append((s_time, sgn))
                cur_sh = want_sh
            tone_events[b].append((onsets[b][k], want_tn, float(rng.uniform(0.0, 2.0 * np.pi))))
            c_row.append(("0" if cur_sh == 0 else "1") + ("0" if want_tn == "down" else "1"))
        cmds.append(c_row)

    dur = CFG.warm + SPACING * K + 0.3
    steps = int(round(dur / dt))
    t_mid = (np.arange(steps) + 0.5) * dt
    sh_arr = np.zeros((B, steps))
    tn_arr = np.zeros((B, steps))
    for b in range(B):
        if noise_std > 0:
            tn_arr[b] = rng.normal(0.0, noise_std, size=steps)
        for st, sgn in shift_events[b]:
            sh_arr[b] += sgn * pulse_shape(t_mid - st)
        for tt, tw, ph in tone_events[b]:
            tn_arr[b] += make_2b_tone(tw, t_mid, tt, dur=0.12, phase=ph)

    v = initial_shift_states(circ, B, rng)
    traj = np.empty((B, steps + 1, circ.topo.n))
    traj[:, 0] = v
    u_zero = np.zeros((B, 2))
    for s_idx in range(steps):
        u = np.concatenate([u_zero, sh_arr[:, s_idx : s_idx + 1], tn_arr[:, s_idx : s_idx + 1]], axis=-1)
        v = exact_step(circ, p, v, u, dt)
        traj[:, s_idx + 1] = v
    L = circ.levels(traj)
    return t1.summarise(t1.score_commands(L, cmds, onsets, dt=dt))


def eval_2b_nonregression(circ: ShiftToneCircuit, p: dict) -> dict:
    """Full 7/7 original W1 suite on old (W, D) path (both Shift and Tone wires silent)."""
    rng = np.random.default_rng(7)
    report = {}

    def run_wd(cmds, onsets, dur, v0, dt=0.001):
        ev = make_events(cmds, onsets)
        _, tr = simulate(circ, p, v0, stream_fn(ev), dur, dt, method="exact")
        return circ.levels(tr)

    B, K = 24, 6
    cmds = [[str(rng.choice(list(COMMANDS))) for _ in range(K)] for _ in range(B)]
    onsets = [[CFG.warm + SPACING * k for k in range(K)] for _ in range(B)]
    dur = CFG.warm + SPACING * K + 0.3
    L = run_wd(cmds, onsets, dur, initial_shift_states(circ, B, rng))
    report["random"] = t1.summarise(t1.score_commands(L, cmds, onsets))

    seqs = [["01"] * 3 + ["00"] * 3, ["00"] * 3 + ["01"] * 3, ["11"] * 3 + ["10"] * 3, ["10"] * 3 + ["11"] * 3]
    cmds2 = [s for s in seqs for _ in range(3)]
    onsets2 = [[CFG.warm + SPACING * k for k in range(6)] for _ in cmds2]
    L2 = run_wd(cmds2, onsets2, dur, initial_shift_states(circ, len(cmds2), rng))
    report["repeats_reversals"] = t1.summarise(t1.score_commands(L2, cmds2, onsets2))

    # 10s hold test WITH half starting Shift OFF and half starting Shift ON!
    Bh = 8
    cmds3 = [[str(rng.choice(list(COMMANDS))) for _ in range(3)] for _ in range(Bh)]
    onsets3 = [[CFG.warm + SPACING * k for k in range(3)] for _ in range(Bh)]
    h0 = onsets3[0][-1] + SETTLE
    sh_init = np.array([0.05, 0.92] * (Bh // 2))
    L3 = run_wd(cmds3, onsets3, h0 + 10.0 + WIN + 0.01, initial_shift_states(circ, Bh, rng, shift_init=sh_init))
    a, b = t1.features(L3, h0, 0.001), t1.features(L3, h0 + 10.0, 0.001)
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

    Bs = 2
    cmds4 = [["01", "11", "00", "10"], ["10", "01", "01", "11"]]
    onsets4 = [[CFG.warm + SPACING * k for k in range(4)] for _ in range(Bs)]
    dur4 = CFG.warm + SPACING * 4
    v0 = initial_shift_states(circ, Bs, rng)
    La = run_wd(cmds4, onsets4, dur4, v0, dt=0.001)
    Lb = run_wd(cmds4, onsets4, dur4, v0, dt=0.0005)
    times = np.arange(int(round(dur4 / 0.001)) + 1) * 0.001
    Lr = circ.levels(reference(circ, p, v0, stream_fn(make_events(cmds4, onsets4)), times))
    worst = dict(half_step=dict(b=0.0, f=0.0), reference=dict(b=0.0, f=0.0))
    for k in range(4):
        t0 = onsets4[0][k] + SETTLE
        fa, fb, fr = t1.features(La, t0, 0.001), t1.features(Lb, t0, 0.0005), t1.features(Lr, t0, 0.001)
        for key, other in (("half_step", fb), ("reference", fr)):
            worst[key]["b"] = max(worst[key]["b"], float(np.abs(fa["b1"] - other["b1"]).max() / B_RANGE * 100))
            worst[key]["f"] = max(worst[key]["f"], float(np.abs(fa["lf2"] - other["lf2"]).max() / F_RANGE * 100))
    report["continuous_state"] = dict(reference=reference_method(), worst_pct_of_range=worst)

    r, rr, h, cs = report["random"], report["repeats_reversals"], report["holding"], worst
    report["checks"] = {
        "Direction >= 99%": r["direction"] >= 0.99,
        "Independence >= 95%": r["independence"] >= 95 / 100,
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

    # Part 2A
    res_2a = run_part_2a()

    # Part 2B
    print("\n================ PART 2B: Mixed-Signal Stateful Shift-Key Circuit ================", flush=True)
    topo = build_shift_tone_topology()
    p_birth = init_shift_tone_params(topo, w1_npz, seed=42)
    print(f"[topo 2B] {topo.describe()} (14 frozen W1 + 21 grown Shift+Tone nodes)", flush=True)

    print("[2B 1/4] Birth identity check (loud Shift + Tone on both new wires)...", flush=True)
    birth_2b = verify_2b_birth_identity(topo, p_birth, w1_npz)
    print(" ", json.dumps(birth_2b), flush=True)
    assert birth_2b["passed"]

    print("[2B 2/4] Training mixed-signal Shift+Tone cluster (W1 100% frozen)...", flush=True)
    p_2b, log_2b = train_2b(topo, p_birth, steps=300, batch_size=20, lr=0.04, seed=42)

    print("[2B 3/4] Testing continuous 6-command streams on EXACT modal solver...", flush=True)
    circ_2b = ShiftToneCircuit(topo)
    tests_2b = {
        "stream_shift_gap_clean": eval_2b_stream(circ_2b, p_2b, mode="gap", noise_std=0.0, B=20, K=6, seed=501),
        "stream_shift_overlap_clean": eval_2b_stream(circ_2b, p_2b, mode="overlap", noise_std=0.0, B=20, K=6, seed=502),
        "stream_shift_gap_noise_0.15": eval_2b_stream(circ_2b, p_2b, mode="gap", noise_std=0.15, B=20, K=6, seed=503),
        "stream_shift_overlap_noise_0.15": eval_2b_stream(circ_2b, p_2b, mode="overlap", noise_std=0.15, B=20, K=6, seed=504),
    }
    for name, r in tests_2b.items():
        print(
            f"  {name:32s} | dir={r['direction']*100:5.1f}% (right_way={r['right_way']*100:5.1f}%) "
            f"| ind={r['independence']*100:5.1f}% | peak={r['peak_within_0.01']*100:5.1f}% | waves={r['waves_present']*100:5.1f}%",
            flush=True,
        )

    print("[2B 4/4] Original W1 7/7 non-regression suite on 35-node Shift+Tone circuit...", flush=True)
    nonreg_2b = eval_2b_nonregression(circ_2b, p_2b)
    for k, ok in nonreg_2b["checks"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}", flush=True)
    print("  holding:", json.dumps(nonreg_2b["holding"]), flush=True)
    print("  continuous_state:", json.dumps(nonreg_2b["continuous_state"]), flush=True)

    out_p = SCRATCH / "mixed_signal_trial2_results.json"
    np.savez(SCRATCH / "mixed_signal_trial2_weights.npz", **p_2b)
    out_p.write_text(
        json.dumps(
            dict(
                part_2a=res_2a,
                part_2b=dict(
                    topology=topo.describe(),
                    tone_freqs_hz=SHIFT_TONE_FREQS,
                    birth_identity=birth_2b,
                    train_log=log_2b,
                    stream_tests=tests_2b,
                    w1_nonregression=nonreg_2b,
                ),
            ),
            indent=2,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[done] Saved Trial 2 results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
