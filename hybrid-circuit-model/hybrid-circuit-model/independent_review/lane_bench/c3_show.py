"""A picture of what a trained network drew on C3's pixel bench: the guide in grey, the ink in black (SVG text).
Written 14 December 2026 by Claude (an AI assistant made by Anthropic). It scores nothing and changes nothing: it runs
vision_draw.py's own bench with vision_trace_lean.py's front ends and policy, and notes where the pen was down.
The strokes shown are the first few of each shape that the bench produced, good or bad; none is picked by result.

usage (from lane_bench/, after C3's networks are trained):
  python -I -B -u c3_show.py --arm LB --seed 1            (trained on pixels)
  python -I -B -u c3_show.py --arm LB --seed 1 --toy      (CH2's network, never trained on pixels)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_trace_lean as vt  # noqa: E402  (C3: front ends, lanes, policy; unchanged)

vd, tt = vt.vd, vt.tt


def record(policy, B, T=1500, seed=7):
    """Run the bench; for each stroke keep its guide and the pen-down stretches of the hand's path."""
    recs, order = {}, []

    def watching(frames, on, off, worlds):
        for w in worlds:
            g = w.guide
            if g is None:
                continue
            r = recs.get(id(g))
            if r is None:
                r = recs[id(g)] = dict(kind=w.kind, guide=g, runs=[[]])
                order.append(r)
            if w.pen:
                r["runs"][-1].append(w.pos.copy())
            elif r["runs"][-1]:
                r["runs"].append([])
        return policy(frames, on, off, worlds)

    res = vd.run_bench(watching, B=B, T=T, seed=seed)
    return order, res


def coverage(r):
    """vision_draw.py's coverage (the guide's share within 1.5 px of the ink) for one recorded stroke."""
    segs = [vd.seg_samples(a, b) for run in r["runs"] for a, b in zip(run[:-1], run[1:])]
    if not segs:
        return 0.0
    return float((vd._min_dist(r["guide"].dense, np.concatenate(segs, 0)) <= 1.5).mean())


def svg(order, per_kind=3, cell=76, pad=18):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{7 * cell}" height="{per_kind * cell + pad}" '
           f'viewBox="0 0 {7 * cell} {per_kind * cell + pad}" font-family="sans-serif" font-size="9">',
           '<rect width="100%" height="100%" fill="white"/>']
    pl = lambda a: " ".join(f"{x:.1f},{y:.1f}" for x, y in a)  # noqa: E731
    for i, k in enumerate(vd.SHAPES):
        out.append(f'<text x="{i * cell + cell / 2}" y="11" text-anchor="middle">{k}</text>')
        for j, r in enumerate([r for r in order if r["kind"] == k][:per_kind]):
            g = r["guide"]
            shift = np.array([i * cell + cell / 2, pad + j * cell + cell / 2]) - 0.5 * (g.pts.min(0) + g.pts.max(0))
            out.append(f'<polyline points="{pl(g.dense[::8] + shift)}" fill="none" stroke="#bbbbbb" stroke-width="3"/>')
            for run in r["runs"]:
                if len(run) > 1:
                    out.append(f'<polyline points="{pl(np.array(run) + shift)}" fill="none" stroke="black" '
                               f'stroke-width="1"/>')
            out.append(f'<text x="{i * cell + 3}" y="{pad + (j + 1) * cell - 3}" fill="#666666">'
                       f'{coverage(r):.2f}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=tt.ARMS, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--streams", type=int, default=24)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    vt.load_fronts()
    net = tt.make(a.arm, a.seed)
    path = tt.ckpt(a.arm, a.seed) if a.toy else vt.ckpt(a.arm, a.seed)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    net.eval()
    order, res = record(vt.net_policy(net, a.streams), a.streams)
    text = svg(order)
    out = vt.OUT / f"drawn_{'toy' if a.toy else 'pix'}_{a.arm}_s{a.seed}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out.name}: {len(text):,} characters; {len(order)} strokes on {a.streams} streams "
          f"(median coverage {res['coverage_median']}, started and finished {res['start_and_finish_pct']}%)")


if __name__ == "__main__":
    main()
