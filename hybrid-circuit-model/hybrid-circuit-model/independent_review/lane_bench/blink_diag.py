"""Why a blink does not make the eye reach for a target already on screen (13 December 2026).
A diagnosis run after V9b and V9c (no pass marks: it measures, it decides nothing). Written by Claude (an AI assistant
made by Anthropic).

For V9r's network (PFR) and V9c's (PFRb), seed 1: 200 power-ons that each have a target on screen, with a blink at
power-on (the periphery starts from the plain background), 100 ticks closed loop, move read as trained (logit > 0), on
time. The same 200 screens twice: with their windows ("windows") and with every window taken away ("plain"), so the
target's burst is either one part of a big burst or the only thing firing. Reported for each: targets hit within 2 s,
the share of ticks the network moves before the hit, its speed against the teacher's, and how well it aims (cosine
between its velocity and the teacher's, over ticks when both move).

usage (from lane_bench/):
  python -I -B -u blink_diag.py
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
import vision_eye_eval as ev  # noqa: E402
import vision_eye_rates as vr  # noqa: E402  (adds the PFR arm)
import vision_eye_blinkp as vc  # noqa: E402  (adds the PFRb arm)
import vision_eye_blink as vb  # noqa: E402

OUT = HERE / "results" / "eye_blinkp"


def load(arm, seed, dev):
    saved = torch.load(ve.ckpt_path(arm, seed), map_location=dev, weights_only=False)
    net = ve.EyeNet(arm, seed).to(dev)
    net.load_state_dict(saved["model"])
    return net.eval()


def screens(n=200, seed=17):
    worlds = []
    b = 0
    while len(worlds) < n:
        w = ve.World(np.random.default_rng([seed, 99, b]), "PFR")
        b += 1
        if w.target is None:
            continue
        worlds.append(w)
    return worlds


def run(net, dev, worlds, T=100):
    B = len(worlds)
    for w in worlds:
        w.frame_age = 0
    retina = ve.PRetina(B)
    retina.ref[:] = vb.BG_LOG                                   # the blink at power-on
    h = torch.zeros(1, B, ve.H, device=dev)
    hit = np.full(B, -1)
    moves = np.zeros(B)
    ticks = np.zeros(B)
    cos, ratio = [], []
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        on, off = retina(frames)
        x = torch.from_numpy(ve.inputs(net.arm, frames, on, off, worlds)).to(dev)[:, None]
        with torch.no_grad():
            lm, v, _, h = net(x, h)
        lm, v = lm[:, 0].double().cpu().numpy(), v[:, 0].double().cpu().numpy()
        for b, w in enumerate(worlds):
            if hit[b] >= 0:
                continue
            tm, tv = w.teacher()
            mv = lm[b] > 0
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
    med = lambda xs: round(float(np.median(xs)), 3) if xs else None  # noqa: E731
    return dict(targets=B, hit_within_2s_pct=round(100.0 * float((hit > 0).mean()), 2),
                move_share_before_hit=round(float(moves.sum() / max(ticks.sum(), 1)), 3),
                speed_ratio_median=med(ratio), aim_cos_median=med(cos), aim_ticks=len(cos))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for arm in ("PFR", "PFRb"):
        net = load(arm, 1, dev)
        for cond in ("windows", "plain"):
            worlds = screens()
            if cond == "plain":
                for w in worlds:
                    w.wins = []
            t0 = time.perf_counter()
            r = run(net, dev, worlds)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            res[f"{arm}_s1_{cond}"] = r
            print(f"{arm} s1 {cond:8s}: {json.dumps(r)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blink_diag.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
