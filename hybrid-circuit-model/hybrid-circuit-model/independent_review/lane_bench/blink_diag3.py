"""Why a blink does not make the eye reach for a target already on screen, part 3 (13 December 2026).
A diagnosis run after blink_diag2.py (no pass marks: it measures, it decides nothing). Written by Claude (an AI assistant
made by Anthropic).

blink_diag2.py found two causes. A blink at power-on fails even on a plain screen (the network's inner state has only
just started), while a blink 0.5 s later finds 99.5% of targets on a plain screen with the pointer left out of the
blink; but with the screen's windows it still finds only 3%, because the windows fire at the same moment. This run asks
whether a different blink avoids the second cause without training: instead of comparing every block with the plain
background, compare it with the mean of the blocks around it (a centre-surround blink, as the retina's cells do), so
that the inside of a large window stays silent and only small things and edges fire.
Same 200 power-on screens with a target, V9r's network (PFR) and V9c's (PFRb), seed 1, the blink 25 ticks after
power-on with the pointer left out:
  plain-background blink (blink_diag2's), and centre-surround blinks over 3 x 3 and 5 x 5 blocks;
  with the screen's windows, and with every window taken away.
Also reported: how many blocks fire at the blink (the size of the burst).

usage (from lane_bench/):
  python -I -B -u blink_diag3.py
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
import vision_eye_blink as vb  # noqa: E402
import blink_diag as bd  # noqa: E402  (loads the networks, makes the screens; adds the PFR and PFRb arms)
import blink_diag2 as b2  # noqa: E402  (the pointer's blocks)

OUT = HERE / "results" / "eye_blinkp"


def box_mean(a, k):
    """Mean over k x k neighbourhoods of each block (edges padded by repeating), a: (B, P, P)."""
    r = k // 2
    p = np.pad(a, ((0, 0), (r, r), (r, r)), mode="edge")
    out = np.zeros_like(a)
    for dy in range(k):
        for dx in range(k):
            out += p[:, dy:dy + a.shape[1], dx:dx + a.shape[2]]
    return out / (k * k)


def blink_ref(frames, kind):
    blk = ve.PRetina.blocks(frames)
    if kind == "background":
        return np.full_like(blk, vb.BG_LOG)
    return np.log(box_mean(blk, int(kind[-1])) + ve.EPS)


def run(net, dev, worlds, kind, blink_at=25, after=100):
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
    fired = None
    for t in range(blink_at + after):
        frames = np.stack([w.render() for w in worlds])
        if t == blink_at:
            now = np.log(ve.PRetina.blocks(frames) + ve.EPS)
            retina.ref[:] = blink_ref(frames, kind)
            for b, w in enumerate(worlds):
                cb = b2.cursor_blocks(w)
                retina.ref[b][cb] = now[b][cb]
        on, off = retina(frames)
        if t == blink_at:
            fired = ((on + off) > 0).reshape(B, -1).sum(1)
        x = torch.from_numpy(ve.inputs(net.arm, frames, on, off, worlds)).to(dev)[:, None]
        with torch.no_grad():
            lm, v, _, h = net(x, h)
        lm, v = lm[:, 0].double().cpu().numpy(), v[:, 0].double().cpu().numpy()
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
                aim_cos_median=round(float(np.median(cos)), 3) if cos else None,
                blocks_firing_median=int(np.median(fired)))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for arm in ("PFR", "PFRb"):
        net = bd.load(arm, 1, dev)
        for kind in ("background", "surround3", "surround5"):
            for scene in ("windows", "plain"):
                worlds = bd.screens()
                if scene == "plain":
                    for w in worlds:
                        w.wins = []
                t0 = time.perf_counter()
                r = run(net, dev, worlds, kind)
                r["seconds"] = round(time.perf_counter() - t0, 1)
                key = f"{arm}_s1_blink25_{kind}_{scene}_masked"
                res[key] = r
                print(f"{key:40s} {json.dumps(r)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blink_diag3.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
