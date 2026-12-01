"""M1 pass test: a fixed split, learned by a local rule.

The circuit's gates are held fixed, and coupled learning trains its
conductances until the output currents split 60 / 30 / 10 across line 1,
line 2 and off. Passes when every share is within 1 percentage point of its
target. Run on several wirings to show it isn't a lucky one.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from learn.coupled import coupled_learning, steady_state  # noqa: E402
from model.circuit import FIXED, G_LOAD, Circuit, build_topology, init_params  # noqa: E402

TARGET_SHARE = np.array([0.60, 0.30, 0.10])
TOTAL = 0.50        # target sum of the three output voltages (sets the overall level)
PASS = 0.01         # +/- 1 percentage point per share


def shares(v, outs):
    x = v[outs]
    return x / x.sum()


def run(seed):
    topo = build_topology(seed=seed)
    circ = Circuit(topo)
    p = init_params(topo, seed)
    r = topo.roles
    outs = [r["OUT1"], r["OUT2"], r["OFF"]]
    # gates held fixed: every non-fixed link becomes a plain learnable conductance
    G0 = circ.base_conductance(p).copy()
    # the drain gets the same fixed load as the lines, so shares are voltage ratios
    drain = circ.output_edges()[2]
    G0[drain] = G_LOAD
    learnable = topo.kind != FIXED
    learnable[drain] = False
    before = shares(steady_state(circ, G0), outs)
    targets = TARGET_SHARE * TOTAL
    score = lambda v: float(np.abs(shares(v, outs) - TARGET_SHARE).max())
    G, hist = coupled_learning(circ, G0, learnable, outs, targets, eta=0.1, alpha=0.5,
                               steps=20000, tol=0.002, score=score, log_every=500)
    after = shares(steady_state(circ, G), outs)
    err = float(np.abs(after - TARGET_SHARE).max())
    return dict(seed=seed, before=before.round(3).tolist(), after=after.round(4).tolist(),
                max_error_pts=round(err * 100, 3), steps=hist[-1][0], passed=err <= PASS)


def main():
    rows = [run(s) for s in (0, 1, 2)]
    print(f"{'wiring':>7s}  {'shares before':>22s}  {'shares after':>26s}  {'error':>7s}  steps")
    for r in rows:
        print(f"{r['seed']:7d}  {str(r['before']):>22s}  {str(r['after']):>26s}  "
              f"{r['max_error_pts']:5.2f}pt  {r['steps']}")
    ok = all(r["passed"] for r in rows)
    print(f"\nTarget 60 / 30 / 10, pass within +/-1 point on every share -> {'PASS' if ok else 'FAIL'}")
    out = ROOT / "reports" / "m1_split.json"
    out.write_text(json.dumps(dict(rows=rows, passed=ok), indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
