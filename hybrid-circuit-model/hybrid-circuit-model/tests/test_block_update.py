"""Pass tests for the block solver (model/block_update.py).

    python tests/test_block_update.py

block_step must give the same states as exact_step on W1, on the grown Trial 1
circuit and on random circuits. W1's own seven tests (tests/test_w1_waves.py,
run unmodified with only the solver swapped) must come out the same on it.
The tolerances were fixed before the first run:

    one step taken from the same state    <= 1e-12 V
    a whole free run (W1, grown circuit)  <= 1e-9  V
    every number in W1's test report      <= 1e-6

Nothing existing is overwritten: W1's tests run against a temporary copy, and
this script writes only runs/block_update_tests.json.
"""
import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.block_update import block_simulate, block_step, solver_for  # noqa: E402
from model.circuit import GATED, LEARNED, Circuit, Topology, build_topology, init_params  # noqa: E402
from model.update import exact_step, simulate  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.streams import COMMANDS, make_events, stream_fn  # noqa: E402
from tasks.waves import WaveConfig, initial_states  # noqa: E402

TOL_STEP, TOL_RUN, TOL_REPORT = 1e-12, 1e-9, 1e-6
CFG = WaveConfig()
DT = 0.001


def compare(circ, p, v0, streams, duration, dt=DT):
    """Largest difference over a free run, and over single steps taken from the same state."""
    _, ta = simulate(circ, p, v0, streams, duration, dt, method="exact")
    _, tb = block_simulate(circ, p, v0, streams, duration, dt, always=True)
    one = 0.0
    for s in range(ta.shape[1] - 1):
        vb = block_step(circ, p, ta[:, s], streams(s * dt + 0.5 * dt), dt, always=True)
        one = max(one, float(np.abs(vb - ta[:, s + 1]).max()))
    return dict(structure=solver_for(circ).describe(), links=int(circ.topo.E), rows=int(ta.shape[0]),
                steps=int(ta.shape[1] - 1), one_step_max_V=one, free_run_max_V=float(np.abs(ta - tb).max()),
                voltage_span=[float(ta.min()), float(ta.max())])


def random_commands(rng, B, K, first, spacing):
    cmds = [[str(rng.choice(list(COMMANDS))) for _ in range(K)] for _ in range(B)]
    onsets = [[first + spacing * k for k in range(K)] for _ in range(B)]
    return cmds, onsets


def w1():
    circ = Circuit(build_wave_topology())
    s = np.load(ROOT / "runs" / "w1_final.npz")
    return circ, {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}


def w1_case(rng):
    circ, p = w1()
    B, K = 8, 6
    cmds, onsets = random_commands(rng, B, K, CFG.warm, CFG.spacing)
    return compare(circ, p, initial_states(circ, B, rng), stream_fn(make_events(cmds, onsets)),
                   CFG.warm + CFG.spacing * K + 0.3)


def grown():
    """The Trial 1 circuit (frozen W1 plus the tone cluster). Needs PyTorch to import."""
    grow = ROOT / "grow"
    if str(grow) not in sys.path:
        sys.path.insert(0, str(grow))
    import grow_tone_trial as g

    circ = g.GrownCircuit(g.build_grown_topology())
    p = {k: v for k, v in np.load(grow / "grow_tone_trial_weights.npz").items()}
    return g, circ, p


def grown_case(rng):
    g, circ, p = grown()
    B, K = 8, 4
    dur = CFG.warm + CFG.spacing * K + 0.3
    steps = int(round(dur / DT))
    t_mid = (np.arange(steps) + 0.5) * DT
    tone_cmds, tone_onsets = random_commands(rng, B, K, CFG.warm, CFG.spacing)
    tone = np.zeros((B, steps))
    for b in range(B):
        for k in range(K):
            tone[b] += g.make_tone_burst(tone_cmds[b][k], t_mid, tone_onsets[b][k], dur=0.12,
                                         phase=float(rng.uniform(0.0, 2.0 * np.pi)))
    wd_cmds, wd_onsets = random_commands(rng, B, K, CFG.warm + 0.35, CFG.spacing)   # old path, between the tones
    u2 = stream_fn(make_events(wd_cmds, wd_onsets))

    def u3(t):
        i = min(steps - 1, int(round(t / DT - 0.5)))
        return np.concatenate([u2(t), tone[:, i:i + 1]], axis=-1)

    return compare(circ, p, g.initial_grown_states(circ, B, rng), u3, dur)


def rail_heavy(n, rng, k=5, pair_frac=0.2):
    """A random circuit shaped like the grown ones: mostly gated rail links, plus small blocks."""
    SRC, GND = n, n + 1
    rows = []
    for i in range(n):
        rows.append((i, GND, LEARNED, -1))
        for _ in range(k):
            rows.append((SRC, i, GATED, int(rng.integers(0, n))))
            rows.append((i, GND, GATED, int(rng.integers(0, n))))
    idx = rng.permutation(np.arange(2, n))
    n_pair = int(pair_frac * n / 2)
    for q in range(n_pair):                                   # pairs joined by a plain link
        rows.append((int(idx[2 * q]), int(idx[2 * q + 1]), LEARNED, -1))
    rest = idx[2 * n_pair:]
    for q in range(len(rest) // 30):                          # a few triples joined by gated links
        a, b, c = (int(x) for x in rest[3 * q:3 * q + 3])
        rows.append((a, b, GATED, int(rng.integers(0, n))))
        rows.append((b, c, GATED, int(rng.integers(0, n))))
    rows = np.array(rows)
    topo = Topology(names=["W", "D"] + [f"N{i}" for i in range(n - 2)], edges=rows[:, :2], kind=rows[:, 2],
                    gate=rows[:, 3], fixed_g=np.zeros(len(rows)), roles=dict(W=0, D=1, OUT1=2, OUT2=3, OFF=4),
                    cap_min=0.002, cap_max=0.2)
    E = topo.E
    p = dict(w=rng.normal(0.0, 1.5, E), a=rng.normal(0.0, 8.0, E), b=rng.normal(-2.0, 2.0, E),
             c=rng.normal(0.0, 1.5, n), k=rng.normal(0.0, 1.0, 2))
    return Circuit(topo), p


def random_cases(rng):
    out = {}
    for seed in range(4):                                     # the M2-style wiring: plain links, one big block
        topo = build_topology(seed=seed)
        cmds, onsets = random_commands(rng, 4, 3, 0.1, 0.3)
        out[f"build_topology(seed={seed})"] = compare(Circuit(topo), init_params(topo, seed),
                                                      rng.uniform(0.0, 1.0, (4, topo.n)),
                                                      stream_fn(make_events(cmds, onsets)), 1.2)
    circ, p = rail_heavy(60, rng)
    phase = np.arange(4)[:, None]
    out["rail-heavy, 60 nodes"] = compare(circ, p, rng.uniform(0.0, 1.0, (4, 60)),
                                          lambda t: np.sin(2 * np.pi * 7.0 * t + phase) * np.ones((1, 2)), 1.5)
    return out


def max_diff(a, b, skip=("seconds", "run")):
    """Largest difference between two test reports; inf if a pass/fail or a key differs."""
    if isinstance(a, dict):
        if not isinstance(b, dict):
            return float("inf")
        return max([max_diff(a[k], b.get(k), skip) for k in a if k not in skip] or [0.0])
    if isinstance(a, bool) or a is None or isinstance(a, str):
        return 0.0 if a == b else float("inf")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b)
    return float("inf")


def w1_seven_tests():
    """Run tests/test_w1_waves.py as it is, once on exact_step and once on block_step."""
    spec = importlib.util.spec_from_file_location("test_w1_waves", ROOT / "tests" / "test_w1_waves.py")
    tw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tw)
    original = tw.simulate

    def on_blocks(circ, p, v0, streams, duration, dt, method="exact"):
        if method != "exact":
            return original(circ, p, v0, streams, duration, dt, method=method)
        return block_simulate(circ, p, v0, streams, duration, dt, always=True)

    reports, seconds = {}, {}
    for name, fn in (("exact_step", original), ("block_step", on_blocks)):
        tmp = Path(tempfile.mkdtemp(prefix="block_update_"))
        try:
            (tmp / "runs").mkdir()
            shutil.copy(ROOT / "runs" / "w1_final.npz", tmp / "runs" / "w1_final.npz")
            tw.ROOT, tw.simulate = tmp, fn                    # the report goes to the temporary copy
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                tw.main("runs/w1_final.npz")
            seconds[name] = round(time.perf_counter() - t0, 1)
            reports[name] = json.loads((tmp / "runs" / "w1_final_tests.json").read_text())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    stored = json.loads((ROOT / "runs" / "w1_final_tests.json").read_text())
    new = reports["block_step"]
    return dict(seconds=seconds, checks_on_block_step=new["checks"],
                holding_on_block_step=new["holding"],
                max_difference_from_exact_step=max_diff(reports["exact_step"], new),
                max_difference_from_stored_report=max_diff(stored, new))


def ms_per_step(step_fn, circ, p, v, u, n_steps, repeats=3):
    """Best of a few timings, in ms per step (other programs on the PC add noise)."""
    for _ in range(min(20, max(1, n_steps // 2))):
        v = step_fn(circ, p, v, u, DT)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(n_steps):
            v = step_fn(circ, p, v, u, DT)
        best = min(best, (time.perf_counter() - t0) / n_steps * 1000)
    return best


def block_path(circ, p, v, u, dt):
    return block_step(circ, p, v, u, dt, always=True)


def speed_row(circ, p, v, u, old_steps, new_steps):
    """block_step is what callers get; block_path forces the block code even where exact_step is used."""
    solver = solver_for(circ)
    row = dict(links=int(circ.topo.E), structure=solver.describe(),
               block_step_uses="exact_step" if solver.use_full else "block path",
               block_step_ms=ms_per_step(block_step, circ, p, v, u, new_steps),
               block_path_ms=ms_per_step(block_path, circ, p, v, u, new_steps))
    if old_steps:
        row["exact_step_ms"] = ms_per_step(exact_step, circ, p, v, u, old_steps, repeats=3 if old_steps >= 100 else 1)
        row["one_step_max_V"] = float(np.abs(exact_step(circ, p, v, u, DT) - block_path(circ, p, v, u, DT)).max())
        row["times_faster"] = round(row["exact_step_ms"] / row["block_step_ms"], 1)
    else:
        row["exact_step_ms"] = None                          # too slow to time at this size
    return row


def speed(rng):
    out = {}
    circ, p = w1()
    out["W1 (14 nodes)"] = speed_row(circ, p, initial_states(circ, 1, rng), np.zeros((1, 2)), 2000, 2000)
    try:
        g, circ, p = grown()
        out["Grown Trial 1 (40 nodes)"] = speed_row(circ, p, g.initial_grown_states(circ, 1, rng),
                                                    np.zeros((1, 3)), 1000, 1000)
    except Exception as err:                                  # noqa: BLE001
        out["Grown Trial 1 (40 nodes)"] = dict(skipped=f"{type(err).__name__}: {err}")
    for n, old_steps, new_steps in ((100, 40, 500), (400, 2, 300), (1600, 0, 200)):
        circ, p = rail_heavy(n, rng)
        out[f"rail-heavy ({n} nodes)"] = speed_row(circ, p, rng.uniform(0.0, 1.0, (1, n)), np.zeros((1, 2)),
                                                   old_steps, new_steps)
    return out


def main():
    rng = np.random.default_rng(11)
    report = dict(tolerances=dict(one_step_V=TOL_STEP, free_run_V=TOL_RUN, report=TOL_REPORT))
    report["w1"] = w1_case(rng)
    try:
        report["grown_trial_1"] = grown_case(rng)
    except Exception as err:                                  # noqa: BLE001  (PyTorch or the trial files missing)
        report["grown_trial_1"] = dict(skipped=f"{type(err).__name__}: {err}")
    report["random_circuits"] = random_cases(rng)
    report["w1_seven_tests"] = w1_seven_tests()
    report["speed"] = speed(rng)

    w, gr, seven, sp = report["w1"], report["grown_trial_1"], report["w1_seven_tests"], report["speed"]
    rand = report["random_circuits"].values()
    grown_ok = "skipped" not in gr
    fast_g, fast_400 = sp["Grown Trial 1 (40 nodes)"], sp["rail-heavy (400 nodes)"]
    checks = {
        "W1: one step within 1e-12 V of exact_step": w["one_step_max_V"] <= TOL_STEP,
        "W1: whole run within 1e-9 V of exact_step": w["free_run_max_V"] <= TOL_RUN,
        "Grown Trial 1 circuit: one step within 1e-12 V": gr["one_step_max_V"] <= TOL_STEP if grown_ok else None,
        "Grown Trial 1 circuit: whole run within 1e-9 V": gr["free_run_max_V"] <= TOL_RUN if grown_ok else None,
        "Random circuits: one step within 1e-12 V": all(r["one_step_max_V"] <= TOL_STEP for r in rand)
                                                   and sp["rail-heavy (100 nodes)"]["one_step_max_V"] <= TOL_STEP
                                                   and fast_400["one_step_max_V"] <= TOL_STEP,
        "W1's seven tests all pass on block_step": all(seven["checks_on_block_step"].values()),
        "W1's test report matches exact_step's within 1e-6": seven["max_difference_from_exact_step"] <= TOL_REPORT,
        "block_step is faster on the grown circuit and at 400 nodes":
            (fast_g["block_step_ms"] < fast_g["exact_step_ms"] if "skipped" not in fast_g else None,
             fast_400["block_step_ms"] < fast_400["exact_step_ms"]),
    }
    last = "block_step is faster on the grown circuit and at 400 nodes"
    checks[last] = None if checks[last][0] is None else all(checks[last])
    report["checks"] = checks

    print(json.dumps(report, indent=1, default=float))
    print()
    for name, ok in checks.items():
        print(f"  {'SKIP' if ok is None else 'PASS' if ok else 'FAIL'}  {name}")
    (ROOT / "runs" / "block_update_tests.json").write_text(json.dumps(report, indent=2, default=float))
    return 0 if all(ok is not False for ok in checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
