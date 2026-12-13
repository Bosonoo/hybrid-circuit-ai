"""Why V9e's front end did not help: does the burst in the plain periphery lanes hold the network back? (13 December 2026)
A diagnosis run after V9e (no pass marks: it measures, it decides nothing). Written by Claude (an AI assistant made by
Anthropic).

V9e's front end points within one block of the target on 98% of target ticks in practice, yet its networks reach for
only 13-16% of the targets a wake-up blink shows. Either the network does not use the front end's three lanes, or the
blink's burst in the 2,048 plain periphery lanes (which the network learned to read as windows changing) holds it back.
On the same 200 power-on screens with a target as blink_diag.py (with their windows), V9e's networks s1-s3, a
centre-surround wake-up blink 25 ticks after power-on with the pointer left out (V9d's), 100 ticks after it:
  normal:   as in V9e's tests;
  hidden:   on the blink tick only, the plain periphery lanes are set to zero before they reach the GRU (the front end
            still sees the burst), so the blink reaches the network only through the front end's three lanes.
Reported: targets hit within 100 ticks of the blink, the share of ticks moving, and the aim.

usage (from lane_bench/):
  python -I -B -u blink_diag4.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402
import vision_eye_wakeblink as vw  # noqa: E402
import vision_eye_where as vx  # noqa: E402
import blink_diag as bd  # noqa: E402  (the 200 power-on screens with a target)

OUT = HERE / "results" / "eye_where"


def run(net, dev, worlds, hidden, blink_at=25, after=100):
    B = len(worlds)
    for w in worlds:
        w.frame_age = 0
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    h = torch.zeros(1, B, ve.H, device=dev)
    hit = np.full(B, -1)
    moves = np.zeros(B)
    ticks = np.zeros(B)
    cos = []
    for t in range(blink_at + after):
        frames = np.stack([w.render() for w in worlds])
        if t == blink_at:
            vw.blink(retina, frames, np.ones(B, dtype=bool))
        on, off = retina(frames)
        x = torch.from_numpy(ve.inputs("PFRw", frames, on, off, worlds)).to(dev)[:, None]
        with torch.no_grad():
            wl = net.where(x)
            if hidden and t == blink_at:
                x = x.clone()
                x[..., :2 * vx.P2] = 0.0
            o, h = net.gru(torch.cat([x, wl.to(x.dtype)], -1), h)
            zz = net.head(o)
        lm = zz[:, 0, 0].double().cpu().numpy()
        v = (ve.VMAX * torch.tanh(zz[:, 0, 1:3])).double().cpu().numpy()
        for b, w in enumerate(worlds):
            if hit[b] >= 0:
                continue
            mv = lm[b] > 0
            if t >= blink_at:
                tm, tv = w.teacher()
                ticks[b] += 1
                moves[b] += mv
                if mv and tm:
                    n1, n2 = float(np.linalg.norm(v[b])), float(np.linalg.norm(tv))
                    if n1 > 1e-6 and n2 > 1e-6:
                        cos.append(float(v[b] @ tv) / (n1 * n2))
            w.step(bool(mv), v[b], None, practice=False)
            if w.event == "hit":
                hit[b] = t + 1
    found = (hit > blink_at) & (hit <= blink_at + after)
    return dict(targets=B, hit_within_2s_of_blink_pct=round(100.0 * float(found.mean()), 2),
                move_share=round(float(moves.sum() / max(ticks.sum(), 1)), 3),
                aim_cos_median=round(float(np.median(cos)), 3) if cos else None)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for seed in (1, 2, 3):
        net = vx.load(seed, dev)
        for hidden in (False, True):
            t0 = time.perf_counter()
            r = run(net, dev, bd.screens(), hidden)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            key = f"PFRw_s{seed}_{'hidden' if hidden else 'normal'}"
            res[key] = r
            print(f"{key:20s} {json.dumps(r)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blink_diag4.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
