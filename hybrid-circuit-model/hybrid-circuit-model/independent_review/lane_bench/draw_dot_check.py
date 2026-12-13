"""Why V10 and V10b never start a stroke: can the eye's periphery tell the start dot from the guide? (13 December 2026)
A check run after V10b's tests (no pass marks: it measures, it decides nothing). Written by Claude (an AI assistant
made by Anthropic).

For 400 fresh guides of vision_draw.py's world (rng seeds 500-899), the periphery's pulses on the tick the guide
appears: the most off pulses on any block the start dot touches, against the off pulses on blocks only the guide
touches. If a guide-only block fires as many pulses as the dot's strongest block, nothing in the periphery marks which
end of the path is the start.

usage (from lane_bench/):
  python -I -B -u draw_dot_check.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_draw as vd  # noqa: E402
import vision_eye as ve  # noqa: E402


def main():
    dot_max, guide_vals, tied, n = [], [], 0, 0
    for i in range(400):
        w = vd.DrawWorld(np.random.default_rng(500 + i))
        w.phase, w.timer = "idle", 1
        r = ve.PRetina(1)
        r.reset(0, w.render())
        w.step(False, np.zeros(2), False, practice=False)
        if w.guide is None:
            continue
        n += 1
        _, off = r(w.render()[None])
        off = off[0]
        g = w.guide
        dm = np.zeros((ve.S, ve.S), dtype=bool)
        cx, cy = (int(round(float(v))) for v in g.start)
        dm[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = True
        db = ve.PRetina.blocks(dm[None].astype(np.float32))[0] > 0
        gb = (ve.PRetina.blocks(g.mask[None].astype(np.float32))[0] > 0) & ~db
        dot_max.append(float(off[db].max()))
        guide_vals.extend(off[gb].tolist())
        tied += int(off[gb].max() >= off[db].max())
    gv, dm_ = np.array(guide_vals), np.array(dot_max)
    print(f"guides: {n}")
    print(f"the dot's strongest block: {dm_.mean():.2f} off pulses on average; 4 (the most a block can give) on "
          f"{100 * np.mean(dm_ == 4):.0f}% of guides")
    print("blocks only the guide touches: " + ", ".join(f"{k} pulses {100 * np.mean(gv == k):.1f}%" for k in range(5)))
    print(f"guides where a guide-only block fires as many pulses as the dot's strongest block: {tied} of {n} "
          f"({100 * tied / n:.0f}%)")


if __name__ == "__main__":
    main()
