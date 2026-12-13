"""Why a blink does not make the eye reach for a target already on screen, part 2 (13 December 2026).
A diagnosis run after blink_diag.py (no pass marks: it measures, it decides nothing). Written by Claude (an AI assistant
made by Anthropic).

blink_diag.py showed that V9r's network ignores a target at power-on even when nothing else is on screen (3% hit within
2 s, and it moves on 10% of ticks). Two differences from a new target in the middle of a stream remain: the network's
inner state has only just started (it is zero at power-on), and the blink also makes the pointer itself fire (it is
brighter than the background). This run separates them, on the same 200 power-on screens with a target, for V9r's
network (PFR) and V9c's (PFRb), seed 1:
  when:    the blink at power-on (tick 0), or 25 ticks (0.5 s) after power-on, the periphery having started normally;
  scene:   with the screen's windows, or with every window taken away ("plain");
  pointer: the pointer's own blocks fire at the blink like everything else, or are left out of the blink ("masked").
Reported for each: targets hit within 100 ticks (2 s) of the blink, the share of ticks the network moves before the
hit, its speed against the teacher's and its aim (cosine with the teacher's velocity, over ticks when both move).

usage (from lane_bench/):
  python -I -B -u blink_diag2.py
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

OUT = HERE / "results" / "eye_blinkp"


def cursor_blocks(w):
    m = np.zeros((ve.S, ve.S), dtype=np.float32)
    cx, cy = int(round(w.pos[0])), int(round(w.pos[1]))
    m[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = 1.0
    return ve.PRetina.blocks(m[None])[0] > 0


def run(net, dev, worlds, blink_at, masked, after=100):
    B = len(worlds)
    for w in worlds:
        w.frame_age = 0
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    h = torch.zeros(1, B, ve.H, device=dev)
    hit = np.full(B, -1)
    early = 0
    moves = np.zeros(B)
    ticks = np.zeros(B)
    cos, ratio = [], []
    for t in range(blink_at + after):
        frames = np.stack([w.render() for w in worlds])
        if t == blink_at:
            now = np.log(ve.PRetina.blocks(frames) + ve.EPS)
            retina.ref[:] = vb.BG_LOG
            if masked:
                for b, w in enumerate(worlds):
                    cb = cursor_blocks(w)
                    retina.ref[b][cb] = now[b][cb]
        on, off = retina(frames)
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
                        ratio.append(min(n1, ve.VMAX) / n2)
            w.step(bool(mv), v[b], None, practice=False)
            if w.event == "hit":
                hit[b] = t + 1
                early += int(t < blink_at)
    med = lambda xs: round(float(np.median(xs)), 3) if xs else None  # noqa: E731
    found = (hit > blink_at) & (hit <= blink_at + after)
    return dict(targets=B, hit_within_2s_of_blink_pct=round(100.0 * float(found.mean()), 2), hit_before_blink=early,
                move_share=round(float(moves.sum() / max(ticks.sum(), 1)), 3), speed_ratio_median=med(ratio),
                aim_cos_median=med(cos), aim_ticks=len(cos))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for arm in ("PFR", "PFRb"):
        net = bd.load(arm, 1, dev)
        for blink_at in (0, 25):
            for scene in ("windows", "plain"):
                for masked in (False, True):
                    worlds = bd.screens()
                    if scene == "plain":
                        for w in worlds:
                            w.wins = []
                    t0 = time.perf_counter()
                    r = run(net, dev, worlds, blink_at, masked)
                    r["seconds"] = round(time.perf_counter() - t0, 1)
                    key = f"{arm}_s1_blink{blink_at}_{scene}_{'masked' if masked else 'pointer_fires'}"
                    res[key] = r
                    print(f"{key:40s} {json.dumps(r)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blink_diag2.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
