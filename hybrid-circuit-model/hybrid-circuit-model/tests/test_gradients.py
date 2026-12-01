"""Checks the hand-written backward pass against finite differences."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from learn.backprop import backward, forward  # noqa: E402
from model.circuit import Circuit, build_topology, copy_params, init_params  # noqa: E402
from tasks.streams import make_events, stream_array  # noqa: E402
from hil.loads import LineLoads, tied_topology  # noqa: E402
from model.wave import build_wave_topology, designed_wave_params  # noqa: E402


def check(circ, p, v0, U, dt, rng, load=None, method="euler"):
    T = U.shape[1]
    proj = rng.normal(0, 1, (v0.shape[0], T + 1, circ.topo.n))

    def loss(q):
        return float((forward(circ, q, v0, U, dt, load=load, method=method) * proj).sum())

    V = forward(circ, p, v0, U, dt, load=load, method=method)
    grads = backward(circ, p, V, U, proj, dt, load=load, method=method)
    worst = 0.0
    for key in ("w", "a", "b", "c", "k"):
        idx = np.flatnonzero(grads[key])
        if len(idx) == 0:
            continue
        pick = rng.choice(idx, size=min(6, len(idx)), replace=False)
        for i in pick:
            h = 1e-6
            qp, qm = copy_params(p), copy_params(p)
            qp[key].flat[i] += h
            qm[key].flat[i] -= h
            num = (loss(qp) - loss(qm)) / (2 * h)
            ana = grads[key].flat[i]
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            if abs(num - ana) < 1e-7:      # below finite-difference noise
                rel = min(rel, 1e-6)
            worst = max(worst, rel)
            print(f"{key}[{i:3d}]  analytic {ana: .6e}  numeric {num: .6e}  rel err {rel:.2e}")
    return worst


def main():
    topo = build_topology(seed=3)
    circ = Circuit(topo)
    p = init_params(topo, 3)
    p["w"] += 1.0
    p["c"] -= 1.0
    rng = np.random.default_rng(0)
    dt, dur = 0.001, 0.25
    ev = make_events([["01", "10"], ["11", "00"]], [[0.02, 0.12], [0.05, 0.15]])
    U = stream_array(ev, dur, dt)
    v0 = 0.3 + rng.normal(0, 0.1, (2, topo.n))
    print("Fixed line loads:")
    worst = check(circ, p, v0, U, dt, rng)

    print("\nSimulated red LEDs on the lines (levels where they conduct):")
    tied = tied_topology(topo)
    load = LineLoads.from_board("led").bind(tied)
    v0 = 0.66 + rng.normal(0, 0.04, (2, topo.n))
    worst = max(worst, check(Circuit(tied), p, v0, U, dt, rng, load=load))

    print("\nWave circuit (ring oscillators), midpoint method:")
    wt = build_wave_topology()
    wp = designed_wave_params(wt)
    wp["k"] += 0.3
    v0 = 0.2 + 0.6 * rng.random((2, wt.n))
    worst = max(worst, check(Circuit(wt), wp, v0, U, dt, rng, method="midpoint"))
    ok = worst < 1e-4
    print(f"\nWorst relative error {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
