"""Pictures for CJ1: what a pair drew, one wish of each kind (15 December 2026).

This is an illustration, not a test, and no mark depends on it. It runs draw_wish.py's own bench, unchanged, on
streams the test does not use (seed 21, 40 streams of 700 ticks), and keeps the FIRST wish of each of the eight
kinds to end, whatever it looks like. For each it writes the wished path and the ink as text, in pixels measured
from the wished path's own corner, so a figure can be drawn from the text elsewhere.

usage (from lane_bench/):
  python -I -B -u draw_wish_samples.py --planner LF --hand LB --seed 1 [--slow]
writes results/draw_wish/samples_<planner>_<hand>_s<seed>.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import draw_wish as dw  # noqa: E402

SEED, B, T = 21, 40, 700


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default=dw.PLANNER, choices=("O", dw.PLANNER, "G"))
    ap.add_argument("--hand", default="LB", choices=("C", "LB", "G"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--slow", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    kept, score = [], dw.score

    def spy(c):
        m = score(c)
        kept.append((c["kind"], c["guide"].pts.copy(), [(p.copy(), q.copy()) for p, q in c["segs"]], m))
        return m

    dw.score = spy
    p_net = None if a.planner == "O" else dw.load_planner(a.planner, a.seed, a.slow)
    h_net = None if a.hand == "C" else dw.load_hand(a.hand, a.seed)
    res = dw.bench(a.planner, a.hand, p_net, h_net, B=B, T=T, seed=SEED)
    fmt = lambda pts: " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)  # noqa: E731
    lines = [f"CJ1 samples: planner {a.planner}, hand {a.hand}, seed {a.seed}{' (slow-event practice)' if a.slow else ''}; "
             f"streams seed {SEED}, {B} streams of {T} ticks; {res['wishes']} wishes ended, {res['right_pct']}% drawn right. "
             "The first wish of each kind to end is kept."]
    for kind in dw.KINDS:
        hit = next((k for k in kept if k[0] == kind), None)
        if hit is None:
            lines.append(f"KIND {kind} none")
            continue
        _, pts, segs, m = hit
        org = pts.min(0)
        lines.append(f"KIND {kind} right={int(m['right'])} cover3={m['cov3']:.3f} stray3={m['stray3']:.3f}")
        lines.append("W " + fmt(pts - org))
        line = []
        for p, q in segs:                                    # ink as polylines; a new one where the pen came back down
            if line and np.abs(line[-1] - p).max() > 1e-9:
                lines.append("D " + fmt(np.array(line) - org))
                line = []
            if not line:
                line.append(p)
            line.append(q)
        if line:
            lines.append("D " + fmt(np.array(line) - org))
    dw.OUT.mkdir(parents=True, exist_ok=True)
    out = dw.OUT / f"samples_{a.planner}_{a.hand}_s{a.seed}{dw.tag(a.slow)}.txt"
    out.write_text("\n".join(lines) + "\n")
    print(lines[0])
    print("wrote", out.name, len(lines), "lines")


if __name__ == "__main__":
    main()
