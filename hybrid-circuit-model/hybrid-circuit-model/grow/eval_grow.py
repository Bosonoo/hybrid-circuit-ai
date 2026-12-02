"""Unified All-Marks Evaluator for Grown W1 Tone-Reader Circuits (TRIAL1_TIGHTEN_BRIEF.md).

Evaluates any grown circuit module + weights file against EVERY mark in Sections A, B, and C
on exact_step at dt = 1 ms (plus halved-step 0.5 ms and SciPy DOP853 checks), using parallel
worker processes across independent test blocks for fast, bit-exact NumPy execution.

Usage:
    python grow/eval_grow.py --module grow_tone_trial --weights grow/grow_tone_trial_weights.npz --out runs/grow_run2_baseline_eval.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GROW_DIR = Path(__file__).resolve().parent
CIRCUIT_ROOT = GROW_DIR.parent
for p in (str(CIRCUIT_ROOT), str(GROW_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model.block_update import block_simulate, block_step as exact_step  # noqa: E402
from model.circuit import Circuit  # noqa: E402
from model.update import reference, reference_method  # noqa: E402


def simulate(circ, p, v0, streams, duration, dt, method="exact"):
    assert method == "exact"
    return block_simulate(circ, p, v0, streams, duration, dt)
from model.wave import build_wave_topology  # noqa: E402
from tasks.streams import COMMANDS, make_events, stream_fn  # noqa: E402
from tasks.waves import WaveConfig, brightness, initial_states, log_rate, top_mean  # noqa: E402

CFG = WaveConfig()
B_RANGE = CFG.b_range
F_RANGE = CFG.f_hi - CFG.f_lo
WIN, SETTLE, SPACING = CFG.win, CFG.settle, CFG.spacing
CMD_LIST = ("00", "01", "10", "11")
W1_NPZ = CIRCUIT_ROOT / "runs" / "w1_final.npz"


def _load_module_and_circuit(module_name: str, weights_path: str):
    mod = importlib.import_module(module_name)
    if hasattr(mod, "build_topology"):
        topo = mod.build_topology()
    else:
        topo = mod.build_grown_topology()
    if hasattr(mod, "make_circuit"):
        circ = mod.make_circuit(topo)
    else:
        circ = mod.GrownCircuit(topo)
    if hasattr(mod, "initial_states_fn"):
        init_fn = mod.initial_states_fn
    else:
        init_fn = mod.initial_grown_states
    p = {k: v.copy() for k, v in np.load(weights_path).items()}
    return mod, topo, circ, init_fn, p


def _features(L, t0, dt):
    s, n = int(round(t0 / dt)), int(round(WIN / dt))
    x1, x2 = L[:, s : s + n, 0], L[:, s : s + n, 1]
    b1, _ = brightness(x1)
    pk1, _ = top_mean(x1)
    lf2, ok2, _ = log_rate(x2, CFG.theta2, dt)
    duty1 = (x1 > 0.5 * pk1[:, None]).mean(1)
    return dict(b1=b1, pk1=pk1, lf2=lf2, ok2=ok2, duty1=duty1)


def _score_commands(L, cmds, onsets, dt=0.001):
    rows = []
    for k in range(len(cmds[0])):
        t = np.array([o[k] for o in onsets])
        pre, post = _features(L, t[0] - WIN, dt), _features(L, t[0] + SETTLE, dt)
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
            rows.append(dict(
                line=line,
                at_edge=bool(at_edge),
                waves=bool(ok and pre["b1"][b] > 0.005),
                move=float(move),
                other=float(other),
                peak=float(abs(dp)),
            ))
    return rows


def _summarise(rows):
    n_total = len(rows)
    n_edge = sum(1 for r in rows if r["at_edge"])
    valid = [r for r in rows if not r["at_edge"] and r["waves"]]
    out = dict(n=len(valid), n_total=n_total, n_excluded_edge=n_edge)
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


# ---------------------------------------------------------------- invariant & birth checks

def check_invariants_and_birth(module_name: str, weights_path: str) -> dict:
    mod, topo, circ, init_fn, p = _load_module_and_circuit(module_name, weights_path)
    base_topo = build_wave_topology()
    base_circ = Circuit(base_topo)
    w1 = np.load(W1_NPZ)
    p_w1 = {k: w1[k].copy() for k in ("w", "a", "b", "c", "k")}

    n_base, e_base = base_topo.n, base_topo.E
    # 1. Exact array equality of W1's 14 nodes and 42 links
    eq = dict(
        w=bool(np.array_equal(p["w"][:e_base], p_w1["w"])),
        a=bool(np.array_equal(p["a"][:e_base], p_w1["a"])),
        b=bool(np.array_equal(p["b"][:e_base], p_w1["b"])),
        c=bool(np.array_equal(p["c"][:n_base], p_w1["c"])),
        k=bool(np.array_equal(p["k"][:2], p_w1["k"])),
    )
    w1_frozen_exact = all(eq.values())

    # 2. Zero plain links touch any W1 node in grown edges
    plain_touch_w1 = []
    for e in range(e_base, topo.E):
        if int(topo.kind[e]) != 2:  # not GATED
            i, j = int(topo.edges[e, 0]), int(topo.edges[e, 1])
            if i < n_base or j < n_base:
                plain_touch_w1.append(dict(edge=e, nodes=(i, j), kind=int(topo.kind[e])))

    # 3. Birth identity on BOTH closed-at-birth params AND training-start params (if available)
    def _run_identity(p_test: dict) -> dict:
        rng = np.random.default_rng(123)
        B = 4
        cmds = [["01", "11", "00", "10"], ["10", "00", "11", "01"], ["01", "01", "10", "10"], ["00", "11", "01", "11"]]
        onsets = [[0.2 + 0.3 * k for k in range(4)] for _ in range(B)]
        u2_fn = stream_fn(make_events(cmds, onsets))
        f_loud = float(list(mod.TONE_FREQS.values())[1])

        def u3_fn(t):
            u2 = u2_fn(t)
            tone = np.full((B, 1), np.sin(2.0 * np.pi * f_loud * t))
            return np.concatenate([u2, tone], axis=-1)

        v0 = init_fn(circ, B, rng)
        _, tr_b = simulate(base_circ, p_w1, v0[:, :n_base].copy(), u2_fn, 1.5, 0.001, method="exact")
        _, tr_g = simulate(circ, p_test, v0, u3_fn, 1.5, 0.001, method="exact")
        diff_all = float(np.max(np.abs(tr_g[:, :, :n_base] - tr_b)))
        diff_out = float(np.max(np.abs(circ.levels(tr_g) - base_circ.levels(tr_b))))
        return dict(max_diff_all_w1_nodes_V=diff_all, max_diff_outputs_V=diff_out, threshold_V=1e-10, passed=bool(diff_all < 1e-10))

    birth_closed = None
    birth_train_start = None
    if hasattr(mod, "init_grown_params"):
        p_birth = mod.init_grown_params(topo, W1_NPZ, seed=42)
        birth_closed = _run_identity(p_birth)
        if hasattr(mod, "get_train_start_params"):
            p_start = mod.get_train_start_params(topo, p_birth)
            birth_train_start = _run_identity(p_start)
        elif hasattr(mod, "DifferentiableGrownCircuit"):
            dm = mod.DifferentiableGrownCircuit(topo, p_birth)
            p_start = dm.export_numpy_params()
            birth_train_start = _run_identity(p_start)

    return dict(
        topology=topo.describe(),
        n_nodes=topo.n,
        n_links=topo.E,
        tone_freqs_hz=dict(mod.TONE_FREQS),
        w1_frozen_exact=w1_frozen_exact,
        w1_frozen_per_array=eq,
        zero_plain_links_touch_w1=(len(plain_touch_w1) == 0),
        plain_links_touching_w1=plain_touch_w1,
        birth_identity_closed=birth_closed,
        birth_identity_train_start=birth_train_start,
    )


# ---------------------------------------------------------------- worker tasks (exact_step)

def _task_old_w1_path(args):
    """Section A: Exact test_w1_waves.py settings (seed 7, B=32x6, 4x4 repeats, Bh=12 holding, Bs=3 step-check)."""
    module_name, weights_path = args
    mod, topo, circ, init_fn, p = _load_module_and_circuit(module_name, weights_path)
    rng = np.random.default_rng(7)
    report = {}

    def run_wd(cmds, onsets, dur, v0, dt=0.001):
        ev = make_events(cmds, onsets)
        _, traj = simulate(circ, p, v0, stream_fn(ev), dur, dt, method="exact")
        return circ.levels(traj)

    # 1) random commands: B=32, K=6 (identical to test_w1_waves.py!)
    B, K = 32, 6
    cmds = [[str(rng.choice(list(COMMANDS))) for _ in range(K)] for _ in range(B)]
    onsets = [[CFG.warm + SPACING * k for k in range(K)] for _ in range(B)]
    dur = CFG.warm + SPACING * K + 0.3
    L = run_wd(cmds, onsets, dur, init_fn(circ, B, rng))
    report["random"] = _summarise(_score_commands(L, cmds, onsets))

    # 2) repeats & reversals: 4 copies of each of the 4 sequences (16 rows x 6)
    seqs = [["01"] * 3 + ["00"] * 3, ["00"] * 3 + ["01"] * 3, ["11"] * 3 + ["10"] * 3, ["10"] * 3 + ["11"] * 3]
    cmds2 = [s for s in seqs for _ in range(4)]
    onsets2 = [[CFG.warm + SPACING * k for k in range(6)] for _ in cmds2]
    L2 = run_wd(cmds2, onsets2, dur, init_fn(circ, len(cmds2), rng))
    report["repeats_reversals"] = _summarise(_score_commands(L2, cmds2, onsets2))

    # 3) holding: Bh=12 rows, 3 commands, then 10 s silent
    Bh = 12
    cmds3 = [[str(rng.choice(list(COMMANDS))) for _ in range(3)] for _ in range(Bh)]
    onsets3 = [[CFG.warm + SPACING * k for k in range(3)] for _ in range(Bh)]
    h0 = onsets3[0][-1] + SETTLE
    L3 = run_wd(cmds3, onsets3, h0 + 10.0 + WIN + 0.01, init_fn(circ, Bh, rng))
    a, b = _features(L3, h0, 0.001), _features(L3, h0 + 10.0, 0.001)
    ok = a["ok2"] & b["ok2"]
    drift_b = np.abs(b["b1"] - a["b1"]) / B_RANGE * 100
    drift_f = np.abs(b["lf2"] - a["lf2"])[ok] / F_RANGE * 100
    drift_p = np.abs(b["pk1"] - a["pk1"])
    report["holding"] = dict(
        brightness_max_pct_per_10s=float(drift_b.max()),
        brightness_median=float(np.median(drift_b)),
        rate_max_pct_per_10s=float(drift_f.max()) if ok.any() else None,
        rate_median=float(np.median(drift_f)) if ok.any() else None,
        peak_max_change=float(drift_p.max()),
        waves_after_10s=float(ok.mean()),
    )

    # 4) continuous state: Bs=3 sequences, half-step & DOP853
    Bs = 3
    cmds4 = [["01", "11", "00", "10"], ["11", "11", "01", "00"], ["10", "01", "01", "11"]]
    onsets4 = [[CFG.warm + SPACING * k for k in range(4)] for _ in range(Bs)]
    dur4 = CFG.warm + SPACING * 4
    v0 = init_fn(circ, Bs, rng)
    La = run_wd(cmds4, onsets4, dur4, v0, dt=0.001)
    Lb = run_wd(cmds4, onsets4, dur4, v0, dt=0.0005)
    times = np.arange(int(round(dur4 / 0.001)) + 1) * 0.001
    Lr = circ.levels(reference(circ, p, v0, stream_fn(make_events(cmds4, onsets4)), times))
    worst = dict(half_step=dict(b=0.0, f=0.0, duty=0.0), reference=dict(b=0.0, f=0.0, duty=0.0))
    for k in range(4):
        t0 = onsets4[0][k] + SETTLE
        fa, fb, fr = _features(La, t0, 0.001), _features(Lb, t0, 0.0005), _features(Lr, t0, 0.001)
        for key, other in (("half_step", fb), ("reference", fr)):
            worst[key]["b"] = max(worst[key]["b"], float(np.abs(fa["b1"] - other["b1"]).max() / B_RANGE * 100))
            worst[key]["f"] = max(worst[key]["f"], float(np.abs(fa["lf2"] - other["lf2"]).max() / F_RANGE * 100))
            worst[key]["duty"] = max(worst[key]["duty"], float(np.abs(fa["duty1"] - other["duty1"]).max() * 100))
    report["continuous_state"] = dict(reference=reference_method(), worst_pct_of_range=worst)

    r, rr, h, cs = report["random"], report["repeats_reversals"], report["holding"], worst
    checks = {
        "w1_direction_ge_99": r["direction"] >= 0.99,
        "w1_independence_ge_95": r["independence"] >= 0.95,
        "w1_peak_ge_95": r["peak_within_0.01"] >= 0.95,
        "w1_waves_100": r["waves_present"] >= 1.0 and h["waves_after_10s"] >= 1.0,
        "w1_holding_le_1pct": h["brightness_max_pct_per_10s"] <= 1.0 and (h["rate_max_pct_per_10s"] or 0.0) <= 1.0,
        "w1_repeats_ge_97": rr["direction"] >= 0.97,
        "w1_continuous_le_1pct": max(cs["half_step"]["b"], cs["half_step"]["f"], cs["reference"]["b"], cs["reference"]["f"]) <= 1.0,
        "tight_holding_le_0.75pct": h["brightness_max_pct_per_10s"] <= 0.75 and (h["rate_max_pct_per_10s"] or 0.0) <= 0.75,
    }
    report["checks"] = checks
    report["passed_all_A"] = all(checks.values())
    return "section_A", report


def _run_tone_batch(mod, topo, circ, init_fn, p, cmds, onsets, dur_burst, noise_std, detune_max, amp_scale, dt, seed):
    rng = np.random.default_rng(seed)
    B = len(cmds)
    K = len(cmds[0])
    duration = onsets[0][-1] + SPACING + 0.3
    steps = int(round(duration / dt))
    t_mid = (np.arange(steps) + 0.5) * dt
    tone = np.zeros((B, steps), dtype=np.float64)
    for b in range(B):
        if noise_std > 0:
            tone[b] = rng.normal(0.0, noise_std, size=steps)
        for k in range(K):
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.9, 1.1)) * amp_scale
            fs = float(rng.uniform(1.0 - detune_max, 1.0 + detune_max)) if detune_max > 0 else 1.0
            tone[b] += mod.make_tone_burst(cmds[b][k], t_mid, onsets[b][k], dur=dur_burst, phase=ph, amp=amp, freq_scale=fs)
    v = init_fn(circ, B, rng)
    traj = np.empty((B, steps + 1, topo.n))
    traj[:, 0] = v
    u0 = np.zeros((B, 2))
    for s_idx in range(steps):
        v = exact_step(circ, p, v, np.concatenate([u0, tone[:, s_idx : s_idx + 1]], axis=-1), dt)
        traj[:, s_idx + 1] = v
    return traj


def _task_tone_condition(args):
    key, module_name, weights_path, B, K, dur_burst, noise_std, detune_max, amp_scale, dt, seed = args
    mod, topo, circ, init_fn, p = _load_module_and_circuit(module_name, weights_path)
    rng_c = np.random.default_rng(seed)
    cmds = [[str(rng_c.choice(CMD_LIST)) for _ in range(K)] for _ in range(B)]
    onsets = [[CFG.warm + SPACING * k for k in range(K)] for _ in range(B)]
    # Match check_trial1.py RNG order when dt check or clean run:
    rng = np.random.default_rng(seed)
    cmds = [[str(rng.choice(CMD_LIST)) for _ in range(K)] for _ in range(B)]
    duration = CFG.warm + SPACING * K + 0.3
    steps = int(round(duration / dt))
    t_mid = (np.arange(steps) + 0.5) * dt
    tone = np.zeros((B, steps), dtype=np.float64)
    for b in range(B):
        if noise_std > 0:
            tone[b] = rng.normal(0.0, noise_std, size=steps)
        for k in range(K):
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.9, 1.1)) * amp_scale
            fs = float(rng.uniform(1.0 - detune_max, 1.0 + detune_max)) if detune_max > 0 else 1.0
            tone[b] += mod.make_tone_burst(cmds[b][k], t_mid, onsets[b][k], dur=dur_burst, phase=ph, amp=amp, freq_scale=fs)
    v = init_fn(circ, B, rng)
    traj = np.empty((B, steps + 1, topo.n))
    traj[:, 0] = v
    u0 = np.zeros((B, 2))
    for s_idx in range(steps):
        v = exact_step(circ, p, v, np.concatenate([u0, tone[:, s_idx : s_idx + 1]], axis=-1), dt)
        traj[:, s_idx + 1] = v
    summ = _summarise(_score_commands(circ.levels(traj), cmds, onsets, dt=dt))
    M1, M2 = topo.roles["M1"], topo.roles["M2"]
    dm = {c: [] for c in CMD_LIST}
    for b in range(B):
        for k in range(K):
            i0 = int(round((onsets[b][k] - 0.01) / dt))
            i1 = int(round((onsets[b][k] + dur_burst + 0.15) / dt))
            c = cmds[b][k]
            node = M1 if c[0] == "0" else M2
            sgn = -1.0 if c[1] == "0" else 1.0
            dm[c].append(sgn * (traj[b, i1, node] - traj[b, i0, node]))
    summ["dM_mV"] = {c: round(float(np.mean(x)) * 1000.0, 2) if x else None for c, x in dm.items()}
    return key, summ


def _task_tone_repeats(args):
    module_name, weights_path, seed = args
    mod, topo, circ, init_fn, p = _load_module_and_circuit(module_name, weights_path)
    seqs = [["01"] * 3 + ["00"] * 3, ["00"] * 3 + ["01"] * 3, ["11"] * 3 + ["10"] * 3, ["10"] * 3 + ["11"] * 3]
    cmds = [s for s in seqs for _ in range(10)]  # 40 x 6 = 240 cmds (>= 200 scored!)
    onsets = [[CFG.warm + SPACING * k for k in range(6)] for _ in cmds]
    traj = _run_tone_batch(mod, topo, circ, init_fn, p, cmds, onsets, 0.12, 0.0, 0.0, 1.0, 0.001, seed)
    return "tone_repeats", _summarise(_score_commands(circ.levels(traj), cmds, onsets, dt=0.001))


def _task_tone_holding(args):
    module_name, weights_path, seed = args
    mod, topo, circ, init_fn, p = _load_module_and_circuit(module_name, weights_path)
    rng = np.random.default_rng(seed)
    Bh = 12
    cmds = [[str(rng.choice(CMD_LIST)) for _ in range(3)] for _ in range(Bh)]
    onsets = [[CFG.warm + SPACING * k for k in range(3)] for _ in range(Bh)]
    h0 = onsets[0][-1] + SETTLE
    dur = h0 + 10.0 + WIN + 0.01
    dt = 0.001
    steps = int(round(dur / dt))
    t_mid = (np.arange(steps) + 0.5) * dt
    tone = np.zeros((Bh, steps), dtype=np.float64)
    for b in range(Bh):
        for k in range(3):
            tone[b] += mod.make_tone_burst(cmds[b][k], t_mid, onsets[b][k], dur=0.12, phase=float(rng.uniform(0, 2 * np.pi)), amp=float(rng.uniform(0.9, 1.1)))
    v = init_fn(circ, Bh, rng)
    traj = np.empty((Bh, steps + 1, topo.n))
    traj[:, 0] = v
    u0 = np.zeros((Bh, 2))
    for s_idx in range(steps):
        v = exact_step(circ, p, v, np.concatenate([u0, tone[:, s_idx : s_idx + 1]], axis=-1), dt)
        traj[:, s_idx + 1] = v
    L = circ.levels(traj)
    a, b = _features(L, h0, dt), _features(L, h0 + 10.0, dt)
    ok = a["ok2"] & b["ok2"]
    drift_b = np.abs(b["b1"] - a["b1"]) / B_RANGE * 100
    drift_f = np.abs(b["lf2"] - a["lf2"])[ok] / F_RANGE * 100
    drift_p = np.abs(b["pk1"] - a["pk1"])
    return "tone_holding", dict(
        brightness_max_pct_per_10s=float(drift_b.max()),
        brightness_median=float(np.median(drift_b)),
        rate_max_pct_per_10s=float(drift_f.max()) if ok.any() else None,
        rate_median=float(np.median(drift_f)) if ok.any() else None,
        peak_max_change=float(drift_p.max()),
        waves_after_10s=float(ok.mean()),
    )


def _task_tone_continuous_7a(args):
    module_name, weights_path, seed = args
    mod, topo, circ, init_fn, p = _load_module_and_circuit(module_name, weights_path)
    rng = np.random.default_rng(seed)
    Bs = 3
    cmds4 = [["01", "11", "00", "10"], ["11", "11", "01", "00"], ["10", "01", "01", "11"]]
    onsets4 = [[CFG.warm + SPACING * k for k in range(4)] for _ in range(Bs)]
    dur4 = CFG.warm + SPACING * 4
    phases = [[float(rng.uniform(0, 2 * np.pi)) for _ in range(4)] for _ in range(Bs)]
    v0 = init_fn(circ, Bs, rng)

    def u3_cont(t):
        t_arr = np.array([t], dtype=np.float64)
        out = np.zeros((Bs, 3), dtype=np.float64)
        for b in range(Bs):
            val = 0.0
            for k in range(4):
                if onsets4[b][k] <= t < onsets4[b][k] + 0.12:
                    val += float(mod.make_tone_burst(cmds4[b][k], t_arr, onsets4[b][k], dur=0.12, phase=phases[b][k])[0])
            out[b, 2] = val
        return out

    _, ta = simulate(circ, p, v0, u3_cont, dur4, 0.001, method="exact")
    _, tb = simulate(circ, p, v0, u3_cont, dur4, 0.0005, method="exact")
    times = np.arange(int(round(dur4 / 0.001)) + 1) * 0.001
    tr = reference(circ, p, v0, u3_cont, times)
    La, Lb, Lr = circ.levels(ta), circ.levels(tb), circ.levels(tr)
    worst = dict(half_step=dict(b=0.0, f=0.0, duty=0.0), reference=dict(b=0.0, f=0.0, duty=0.0))
    for k in range(4):
        t0 = onsets4[0][k] + SETTLE
        fa, fb, fr = _features(La, t0, 0.001), _features(Lb, t0, 0.0005), _features(Lr, t0, 0.001)
        for key, other in (("half_step", fb), ("reference", fr)):
            worst[key]["b"] = max(worst[key]["b"], float(np.abs(fa["b1"] - other["b1"]).max() / B_RANGE * 100))
            worst[key]["f"] = max(worst[key]["f"], float(np.abs(fa["lf2"] - other["lf2"]).max() / F_RANGE * 100))
            worst[key]["duty"] = max(worst[key]["duty"], float(np.abs(fa["duty1"] - other["duty1"]).max() * 100))
    return "tone_continuous_7a", dict(reference=reference_method(), worst_pct_of_range=worst)


def _task_section_C_probes(args):
    """Marks 10 (tone length), 11 (other tones), 12 (noise alone), plus unmarked starting-level diagnostic."""
    module_name, weights_path = args
    mod, topo, circ, init_fn, p = _load_module_and_circuit(module_name, weights_path)
    M1, M2 = topo.roles["M1"], topo.roles["M2"]
    f_list = [float(mod.TONE_FREQS[c]) for c in CMD_LIST]
    f0 = f_list[0]

    def run_single(freqs, dur=0.12, amp=1.0, noise=0.0, dt=0.001, total=0.50, phase=0.0, seed=5, m_init=None):
        rng = np.random.default_rng(seed)
        B = len(freqs) + 1
        on = CFG.warm
        steps = int(round((on + total) / dt))
        t_mid = (np.arange(steps) + 0.5) * dt
        tone = np.zeros((B, steps), dtype=np.float64)
        for b, f in enumerate(freqs):
            if f:
                tone[b] = mod.make_tone_burst("00", t_mid, on, dur=dur, amp=amp, phase=phase, freq_scale=f / f0)
            if noise:
                tone[b] += rng.normal(0.0, noise, steps)
        v = init_fn(circ, B, rng)
        v[:] = v[0]
        if m_init is not None:
            v[:, M1], v[:, M2] = m_init[0], m_init[1]
        i0 = int(round((on - 0.01) / dt))
        v_at = None
        u0 = np.zeros((B, 2))
        for s_idx in range(steps):
            if s_idx == i0:
                v_at = v.copy()
            v = exact_step(circ, p, v, np.concatenate([u0, tone[:, s_idx : s_idx + 1]], axis=-1), dt)
        d = (v - v_at)[:, [M1, M2]] * 1000.0
        return [(round(float(x[0] - d[-1, 0]), 2), round(float(x[1] - d[-1, 1]), 2)) for x in d[:-1]]

    # Mark 10: Tone length (50, 80, 120, 180, 300 ms) averaged across 4 phases (0, pi/2, pi, 3pi/2)
    # Note: total >= dur + 0.35 so burst finishes & settles cleanly
    phases = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
    dur_results = {}
    dur_signed_mean = {}
    for dur in (0.05, 0.08, 0.12, 0.18, 0.30):
        per_phase = [run_single(f_list, dur=dur, total=dur + 0.35, phase=ph, m_init=(0.62, 0.50)) for ph in phases]
        cmd_means = {}
        for idx, c in enumerate(CMD_LIST):
            axis = 0 if c[0] == "0" else 1
            sgn = -1.0 if c[1] == "0" else 1.0
            vals = [sgn * pp[idx][axis] for pp in per_phase]
            cmd_means[c] = round(float(np.mean(vals)), 2)
        dur_results[str(dur)] = dict(mean_signed_mV=cmd_means, phase0_raw_dM1_dM2=dict(zip(CMD_LIST, per_phase[0])))
        dur_signed_mean[dur] = cmd_means

    rel_80 = {c: round(dur_signed_mean[0.08][c] / dur_signed_mean[0.12][c], 3) if abs(dur_signed_mean[0.12][c]) > 1e-3 else None for c in CMD_LIST}
    rel_300 = {c: round(dur_signed_mean[0.30][c] / dur_signed_mean[0.12][c], 3) if abs(dur_signed_mean[0.12][c]) > 1e-3 else None for c in CMD_LIST}

    # Mark 11: Other tones (midpoints between neighboring command tones, 50 Hz, 60 Hz, 2*f_top; plus unmarked 0.5*f_low)
    sorted_f = sorted(f_list)
    mids_arith = [round(0.5 * (sorted_f[i] + sorted_f[i + 1]), 2) for i in range(3)]
    mids_geom = [round(float(np.sqrt(sorted_f[i] * sorted_f[i + 1])), 2) for i in range(3)]
    scored_other_freqs = sorted(set(mids_arith + mids_geom + [50.0, 60.0, round(2.0 * sorted_f[-1], 2)]))
    # Remove any accidental exact command frequency
    scored_other_freqs = [f for f in scored_other_freqs if all(abs(f - cf) > 1e-3 for cf in sorted_f)]
    half_low = round(0.5 * sorted_f[0], 2)
    all_other = [half_low] + scored_other_freqs
    other_per_phase = [run_single(all_other, dur=0.12, total=0.50, phase=ph, m_init=(0.62, 0.50)) for ph in phases]
    other_report = {}
    worst_scored_other_mV = 0.0
    for idx, f in enumerate(all_other):
        max_abs = max(max(abs(pp[idx][0]), abs(pp[idx][1])) for pp in other_per_phase)
        mean_d = (round(float(np.mean([pp[idx][0] for pp in other_per_phase])), 2), round(float(np.mean([pp[idx][1] for pp in other_per_phase])), 2))
        is_scored = (f != half_low)
        other_report[str(f)] = dict(scored=is_scored, max_abs_mV=round(float(max_abs), 2), mean_dM1_dM2_mV=mean_d, phase0_dM1_dM2_mV=other_per_phase[0][idx])
        if is_scored:
            worst_scored_other_mV = max(worst_scored_other_mV, float(max_abs))

    # Mark 12: Noise alone for 3 s at sigma = 0.10, 0.25 (scored <= 2 mV) and 0.50 (diagnostic)
    noise_report = {}
    worst_noise_scored_mV = 0.0
    for ns in (0.10, 0.25, 0.50):
        rows = run_single([0, 0, 0, 0], noise=ns, total=3.0, seed=5)
        mx = max(max(abs(a), abs(b)) for a, b in rows)
        noise_report[str(ns)] = dict(rows_dM1_dM2_mV=rows, max_abs_mV=round(float(mx), 2))
        if ns in (0.10, 0.25):
            worst_noise_scored_mV = max(worst_noise_scored_mV, float(mx))

    # Unmarked diagnostic: starting memory levels (0.48, 0.33), (0.62, 0.50), (0.76, 0.70)
    start_levels = {}
    for m1, m2 in ((0.48, 0.33), (0.62, 0.50), (0.76, 0.70)):
        r_sl = run_single(f_list, dur=0.12, total=0.40, phase=0.0, seed=5, m_init=(m1, m2))
        start_levels[f"M1={m1:.2f}_M2={m2:.2f}"] = dict(zip(CMD_LIST, r_sl))

    return "section_C_probes", dict(
        tone_length=dict(by_duration_s=dur_results, rel_80ms_vs_120ms=rel_80, rel_300ms_vs_120ms=rel_300),
        other_tones=dict(freqs=other_report, worst_scored_max_abs_mV=round(worst_scored_other_mV, 2)),
        noise_alone_3s=dict(by_sigma=noise_report, worst_scored_max_abs_mV=round(worst_noise_scored_mV, 2)),
        starting_levels_unmarked=start_levels,
    )


def evaluate_all(module_name: str, weights_path: str, seed_base: int = 2000, workers: int = 6) -> dict:
    t0 = time.perf_counter()
    inv = check_invariants_and_birth(module_name, weights_path)

    # B >= 200 scored commands: B=44, K=6 -> 264 total commands (~235-250 non-edge scored)
    B_200, K_200 = 44, 6
    cond_specs = [
        ("clean_120ms", B_200, K_200, 0.12, 0.0, 0.0, 1.0, 0.001, seed_base + 1),
        ("short_80ms", B_200, K_200, 0.08, 0.0, 0.0, 1.0, 0.001, seed_base + 2),
        ("long_180ms", B_200, K_200, 0.18, 0.0, 0.0, 1.0, 0.001, seed_base + 3),
        ("pitch_detune_8pct", B_200, K_200, 0.12, 0.0, 0.08, 1.0, 0.001, seed_base + 4),
        ("noise_0.10", B_200, K_200, 0.12, 0.10, 0.0, 1.0, 0.001, seed_base + 5),
        ("noise_0.25", B_200, K_200, 0.12, 0.25, 0.0, 1.0, 0.001, seed_base + 6),
        ("combined_stress", B_200, K_200, 0.10, 0.15, 0.06, 1.0, 0.001, seed_base + 7),
        # Mark 9: loudness x0.5, x0.7, x1.4, x2.0 (>= 200 scored commands each!)
        ("loudness_x0.5", B_200, K_200, 0.12, 0.0, 0.0, 0.5, 0.001, seed_base + 11),
        ("loudness_x0.7", B_200, K_200, 0.12, 0.0, 0.0, 0.7, 0.001, seed_base + 12),
        ("loudness_x1.4", B_200, K_200, 0.12, 0.0, 0.0, 1.4, 0.001, seed_base + 13),
        ("loudness_x2.0", B_200, K_200, 0.12, 0.0, 0.0, 2.0, 0.001, seed_base + 14),
        # Mark 7b: halved-step dM check (clean 120 ms, B=24, K=4 at dt=1ms and dt=0.5ms)
        ("halfstep_dt1", 24, 4, 0.12, 0.0, 0.0, 1.0, 0.001, seed_base + 21),
        ("halfstep_dt05", 24, 4, 0.12, 0.0, 0.0, 1.0, 0.0005, seed_base + 21),
    ]

    results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_task_old_w1_path, (module_name, weights_path)),
            ex.submit(_task_tone_repeats, (module_name, weights_path, seed_base + 31)),
            ex.submit(_task_tone_holding, (module_name, weights_path, seed_base + 32)),
            ex.submit(_task_tone_continuous_7a, (module_name, weights_path, seed_base + 33)),
            ex.submit(_task_section_C_probes, (module_name, weights_path)),
        ]
        for cs in cond_specs:
            futs.append(ex.submit(_task_tone_condition, (cs[0], module_name, weights_path, *cs[1:])))
        for fut in as_completed(futs):
            k, v = fut.result()
            results[k] = v
            print(f"  [done] {k} ({time.perf_counter() - t0:.1f}s)", flush=True)

    sec_A = results["section_A"]
    cond_keys_7 = ["clean_120ms", "short_80ms", "long_180ms", "pitch_detune_8pct", "noise_0.10", "noise_0.25", "combined_stress"]
    loud_keys = ["loudness_x0.5", "loudness_x0.7", "loudness_x1.4", "loudness_x2.0"]
    conds_7 = {k: results[k] for k in cond_keys_7}
    louds = {k: results[k] for k in loud_keys}
    th = results["tone_holding"]
    tr = results["tone_repeats"]
    tc7a = results["tone_continuous_7a"]
    dm1 = results["halfstep_dt1"]["dM_mV"]
    dm05 = results["halfstep_dt05"]["dM_mV"]
    dm_rel_pct = {
        c: round(abs(dm05[c] - dm1[c]) / max(abs(dm1[c]), 1e-6) * 100.0, 2)
        for c in CMD_LIST
    }
    sec_C = results["section_C_probes"]

    # Compute exact pass/fail table for EVERY mark!
    w7a = tc7a["worst_pct_of_range"]
    worst_7a = max(w7a["half_step"]["b"], w7a["half_step"]["f"], w7a["reference"]["b"], w7a["reference"]["f"])
    rel80 = sec_C["tone_length"]["rel_80ms_vs_120ms"]
    rel300 = sec_C["tone_length"]["rel_300ms_vs_120ms"]
    m10_ok = all(
        (rel80[c] is not None and 0.70 <= rel80[c] <= 1.30) and (rel300[c] is not None and 0.70 <= rel300[c] <= 1.30)
        for c in CMD_LIST
    )

    clean = conds_7["clean_120ms"]
    marks = {
        "INV_w1_frozen_exact": inv["w1_frozen_exact"],
        "INV_zero_plain_links_w1": inv["zero_plain_links_touch_w1"],
        "A_old_path_7_checks": all(sec_A["checks"][k] for k in sec_A["checks"] if k.startswith("w1_")),
        "A_old_path_holding_le_0.75pct": sec_A["checks"]["tight_holding_le_0.75pct"],
        "B1_direction_ge_90_all_7": all(conds_7[k]["direction"] >= 0.90 for k in cond_keys_7),
        "B2_independence_ge_95_all_7": all(conds_7[k]["independence"] >= 0.95 for k in cond_keys_7),
        "B3_peak_ge_95_all_7": all(conds_7[k]["peak_within_0.01"] >= 0.95 for k in cond_keys_7),
        "B4_waves_100_all": all(conds_7[k]["waves_present"] >= 1.0 for k in cond_keys_7) and th["waves_after_10s"] >= 1.0,
        "B5_tone_holding_le_0.75pct": th["brightness_max_pct_per_10s"] <= 0.75 and (th["rate_max_pct_per_10s"] or 0.0) <= 0.75,
        "B6_tone_repeats_direction_ge_90": tr["direction"] >= 0.90,
        "B7a_tone_continuous_le_1pct": worst_7a <= 1.0,
        "B7b_halved_step_dM_le_5pct": max(dm_rel_pct.values()) <= 5.0,
        "B8_step_size_3_to_12pct": (3.0 <= clean["line1"]["median_move_pct"] <= 12.0) and (3.0 <= clean["line2"]["median_move_pct"] <= 12.0),
        "C9_loudness_direction_ge_90_all_4": all(louds[k]["direction"] >= 0.90 for k in loud_keys),
        "C10_tone_length_within_30pct": m10_ok,
        "C11_other_tones_le_10mV": sec_C["other_tones"]["worst_scored_max_abs_mV"] <= 10.0,
        "C12_noise_alone_le_2mV": sec_C["noise_alone_3s"]["worst_scored_max_abs_mV"] <= 2.0,
    }

    try:
        weights_str = Path(weights_path).resolve().relative_to(CIRCUIT_ROOT.resolve()).as_posix()
    except ValueError:
        weights_str = Path(weights_path).name

    report = dict(
        module=module_name,
        weights=weights_str,
        seed_base=seed_base,
        seconds=round(time.perf_counter() - t0, 1),
        invariants=inv,
        section_A_old_path=sec_A,
        section_B_tone_path=dict(
            conditions_7=conds_7,
            repeats_reversals=tr,
            holding_after_tones=th,
            continuous_state_7a=tc7a,
            halved_step_dM_7b=dict(dM_1ms_mV=dm1, dM_05ms_mV=dm05, rel_change_pct=dm_rel_pct),
        ),
        section_C_tone_specific=dict(
            loudness=louds,
            **sec_C,
        ),
        marks=marks,
        n_marks_passed=sum(bool(v) for v in marks.values()),
        n_marks_total=len(marks),
        all_marks_passed=all(marks.values()),
    )
    return report


def print_summary(rep: dict):
    print("\n==================== ALL-MARKS SUMMARY ====================", flush=True)
    print(f"Module: {rep['module']} | Weights: {rep['weights']} | Time: {rep['seconds']}s", flush=True)
    inv = rep["invariants"]
    print(f"W1 frozen exact: {inv['w1_frozen_exact']} | Zero plain links to W1: {inv['zero_plain_links_touch_w1']}", flush=True)
    if inv["birth_identity_closed"]:
        print(f"Birth identity (closed):      {inv['birth_identity_closed']['max_diff_all_w1_nodes_V']:.3e} V", flush=True)
    if inv["birth_identity_train_start"]:
        print(f"Birth identity (train-start): {inv['birth_identity_train_start']['max_diff_all_w1_nodes_V']:.3e} V", flush=True)
    print("\n--- Section A: Old (W, D) Path ---", flush=True)
    hA = rep["section_A_old_path"]["holding"]
    print(f"  Random dir={rep['section_A_old_path']['random']['direction']*100:.1f}% | Hold B={hA['brightness_max_pct_per_10s']:.2f}% R={hA['rate_max_pct_per_10s']:.2f}%", flush=True)
    print("\n--- Section B: Tone Path (headline = direction, >= 200 scored) ---", flush=True)
    for k, v in rep["section_B_tone_path"]["conditions_7"].items():
        print(f"  {k:20s} n={v['n']:3d} (edge={v['n_excluded_edge']:2d}) | dir={v['direction']*100:5.1f}% (rw={v['right_way']*100:5.1f}%) | ind={v['independence']*100:5.1f}% | L1={v['line1']['median_move_pct']:.2f}% L2={v['line2']['median_move_pct']:.2f}%", flush=True)
    hB = rep["section_B_tone_path"]["holding_after_tones"]
    print(f"  tone_holding         Hold B={hB['brightness_max_pct_per_10s']:.2f}% R={hB['rate_max_pct_per_10s']:.2f}%", flush=True)
    rB = rep["section_B_tone_path"]["repeats_reversals"]
    print(f"  tone_repeats         n={rB['n']:3d} | dir={rB['direction']*100:5.1f}% (rw={rB['right_way']*100:5.1f}%)", flush=True)
    print(f"  halved_step_dM_7b    {rep['section_B_tone_path']['halved_step_dM_7b']['rel_change_pct']}", flush=True)
    print("\n--- Section C: Tone-Specific ---", flush=True)
    for k, v in rep["section_C_tone_specific"]["loudness"].items():
        print(f"  {k:20s} n={v['n']:3d} | dir={v['direction']*100:5.1f}% (rw={v['right_way']*100:5.1f}%) | dM={v['dM_mV']}", flush=True)
    tl = rep["section_C_tone_specific"]["tone_length"]
    print(f"  tone_length rel 80ms:  {tl['rel_80ms_vs_120ms']}", flush=True)
    print(f"  tone_length rel 300ms: {tl['rel_300ms_vs_120ms']}", flush=True)
    print(f"  other_tones worst:     {rep['section_C_tone_specific']['other_tones']['worst_scored_max_abs_mV']} mV", flush=True)
    print(f"  noise_alone worst:     {rep['section_C_tone_specific']['noise_alone_3s']['worst_scored_max_abs_mV']} mV", flush=True)
    print("\n--- Pass/Fail Marks ---", flush=True)
    for k, ok in rep["marks"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}", flush=True)
    print(f"\nTOTAL: {rep['n_marks_passed']} / {rep['n_marks_total']} marks passed.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 8))
    args = ap.parse_args()

    rep = evaluate_all(args.module, args.weights, seed_base=args.seed_base, workers=args.workers)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2, default=float) + "\n", encoding="utf-8")
    print_summary(rep)
    print(f"\nSaved full evaluation to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
