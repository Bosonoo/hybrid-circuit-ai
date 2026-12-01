"""M1 pass test: the state is continuous.

Runs the same command streams through the circuit at three step sizes and
compares each run with an adaptive high-order ODE solver. Passes when every
step size stays within 1% of the line range of the reference, on an ordinary
circuit and on deliberately fast ones (short time constants, strong gates).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.circuit import Circuit, build_topology, copy_params, init_params  # noqa: E402
from model.update import reference, reference_method, rest_state, simulate  # noqa: E402
from tasks.streams import COMMANDS, make_events, stream_fn  # noqa: E402

R = 0.6            # line range used for scoring (normalised volts)
PASS = 0.01        # 1% of range
DURATION = 2.0


def fast(p, gain=3.0):
    """Push a circuit toward its fastest, most nonlinear corner."""
    q = copy_params(p)
    q["w"] = q["w"] + 2.0
    q["c"] = np.full_like(q["c"], -3.0)
    q["a"] = q["a"] * gain
    return q


def random_sequences(rng, B, n_cmd=5):
    cmds, times = [], []
    for _ in range(B):
        cmds.append([str(rng.choice(list(COMMANDS))) for _ in range(n_cmd)])
        times.append(list(0.15 + 0.35 * np.arange(n_cmd)))
    return make_events(cmds, times)


def time_constants(circ, p, v):
    G = circ.conductances(p, v)
    gtot = np.abs(circ.Mf) @ G[0]
    return circ.capacitance(p) / gtot


def run_case(name, circ, p, events):
    u = stream_fn(events)
    B = events.shape[0]
    v0 = rest_state(circ, p, batch=B)
    tau = time_constants(circ, p, v0)
    sample = np.arange(0, DURATION + 1e-9, 0.002)
    t0 = time.time()
    ref = circ.levels(reference(circ, p, v0, u, sample))
    row = dict(case=name, tau_min_ms=float(tau.min() * 1e3), ref_seconds=round(time.time() - t0, 1))
    for method, dt in (("exact", 0.002), ("exact", 0.001), ("exact", 0.0005), ("euler", 0.001)):
        _, traj = simulate(circ, p, v0, u, DURATION, dt, method)
        lv = circ.levels(traj[:, :: int(round(0.002 / dt))])
        row[f"{method}_{dt * 1e3:g}ms_pct"] = float(np.abs(lv - ref).max() / R * 100)
    row["level_span"] = float(ref.max() - ref.min())
    return row


def main():
    rng = np.random.default_rng(7)
    rows = []
    for seed in (0, 1):
        topo = build_topology(seed=seed)
        circ = Circuit(topo)
        p = init_params(topo, seed)
        ev = random_sequences(rng, B=3)
        rows.append(run_case(f"seed {seed}, as initialised", circ, p, ev))
        rows.append(run_case(f"seed {seed}, fast corner", circ, fast(p), ev))

    exact_cols = [k for k in rows[0] if k.startswith("exact")]
    worst = max(r[k] for r in rows for k in exact_cols)
    passed = worst <= PASS * 100
    print(f"{'case':28s} {'tau min':>8s} " + " ".join(f"{k:>18s}" for k in exact_cols + ['euler_1ms_pct']))
    for r in rows:
        print(f"{r['case']:28s} {r['tau_min_ms']:7.1f}ms " +
              " ".join(f"{r[k]:17.4f}%" for k in exact_cols + ['euler_1ms_pct']))
    print(f"\nReference: {reference_method()}")
    print(f"Worst exact-update error vs reference: {worst:.4f}% of range "
          f"(pass mark {PASS * 100:.0f}%) -> {'PASS' if passed else 'FAIL'}")
    out = ROOT / "reports" / "m1_continuity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(rows=rows, worst_pct=worst, passed=passed, reference=reference_method()), indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
