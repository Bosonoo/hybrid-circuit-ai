"""Diagnosis of V10's drawing networks (13 December 2026): where does the closed loop break down?
Not a test with marks: it reads the three trained networks (draw_s1..3.pt) on 40 fresh streams of 900 ticks and
records, tick by tick, what the network does against what the teacher would do from the same state.

usage (from lane_bench/):  python -I -B -u draw_diag.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_draw as vd  # noqa: E402
import vision_eye as ve  # noqa: E402


def diag(seed, dev, B=40, T=900, bench_seed=31):
    saved = torch.load(vd.ckpt_path(seed), map_location=dev, weights_only=False)
    net = vd.DrawNet(seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    worlds = [vd.DrawWorld(np.random.default_rng([bench_seed, 5, b])) for b in range(B)]
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    h = torch.zeros(1, B, vd.H, device=dev)
    rec = {k: [] for k in ("approach_dist", "approach_pen", "approach_move", "approach_cos", "approach_speed_ratio",
                           "trace_cos", "trace_speed", "trace_dist", "trace_pen", "idle_move", "idle_pen")}
    strokes = []
    cur = [None] * B
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        on, off = retina(frames)
        x = torch.from_numpy(vd.inputs(frames, on, off, worlds)).to(dev)[:, None]
        with torch.no_grad():
            lm, v, lp, h = net(x, h)
        mv = (lm[:, 0] > 0).cpu().numpy()
        vv = v[:, 0].double().cpu().numpy()
        pn = (lp[:, 0] > 0).cpu().numpy()
        for b, w in enumerate(worlds):
            tm, tv, tp = w.teacher()
            if w.guide is not None and w.phase == "approach" and w.react == 0:
                d = float(np.linalg.norm(w.guide.start - w.pos))
                rec["approach_dist"].append(d)
                rec["approach_pen"].append(bool(pn[b]))
                rec["approach_move"].append(bool(mv[b]))
                if tm and np.linalg.norm(tv) > 1e-6 and np.linalg.norm(vv[b]) > 1e-6:
                    rec["approach_cos"].append(float(np.dot(vv[b], tv) / (np.linalg.norm(vv[b]) * np.linalg.norm(tv))))
                    rec["approach_speed_ratio"].append(float(np.linalg.norm(vv[b]) / np.linalg.norm(tv)))
                c = cur[b]
                if c is not None:
                    c["min_dist"] = min(c["min_dist"], d)
                    if pn[b] and c["first_press_dist"] is None:
                        c["first_press_dist"] = d
            elif w.guide is not None and w.phase == "trace":
                rec["trace_pen"].append(bool(pn[b]))
                rec["trace_dist"].append(w.guide.nearest(w.pos, 0.0, w.guide.L)[1])
                if tm and np.linalg.norm(tv) > 1e-6 and np.linalg.norm(vv[b]) > 1e-6:
                    rec["trace_cos"].append(float(np.dot(vv[b], tv) / (np.linalg.norm(vv[b]) * np.linalg.norm(tv))))
                    rec["trace_speed"].append(float(np.linalg.norm(vv[b])))
            elif w.guide is None:
                rec["idle_move"].append(bool(mv[b]))
                rec["idle_pen"].append(bool(pn[b]))
            w.step(bool(mv[b]), vv[b], bool(pn[b]), practice=False)
            if w.event == "guide":
                cur[b] = dict(kind=w.kind, start_dist=float(np.linalg.norm(w.guide.start - w.pos)), min_dist=1e9,
                              first_press_dist=None, started=False)
            elif w.event == "pressed_start" and cur[b] is not None:
                cur[b]["started"] = True
            elif w.event in ("gone", "missed") and cur[b] is not None:
                cur[b]["end"] = w.event
                strokes.append(cur[b])
                cur[b] = None
    q = lambda xs, p: round(float(np.percentile(xs, p)), 3) if xs else None  # noqa: E731
    m = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    out = dict(
        seed=seed, strokes=len(strokes), started=sum(s["started"] for s in strokes),
        stroke_min_dist_to_dot_median=q([s["min_dist"] for s in strokes], 50),
        stroke_min_dist_to_dot_p90=q([s["min_dist"] for s in strokes], 90),
        strokes_reaching_2px=sum(s["min_dist"] <= 2.0 for s in strokes),
        strokes_reaching_05px=sum(s["min_dist"] <= 0.5 for s in strokes),
        first_press_dist_median=q([s["first_press_dist"] for s in strokes if s["first_press_dist"] is not None], 50),
        strokes_with_any_press_in_approach=sum(s["first_press_dist"] is not None for s in strokes),
        approach_ticks=len(rec["approach_dist"]), approach_dist_median=q(rec["approach_dist"], 50),
        approach_move_share=m(rec["approach_move"]), approach_pen_share=m(rec["approach_pen"]),
        approach_cos_median=q(rec["approach_cos"], 50), approach_speed_ratio_median=q(rec["approach_speed_ratio"], 50),
        trace_ticks=len(rec["trace_pen"]), trace_pen_share=m(rec["trace_pen"]), trace_cos_median=q(rec["trace_cos"], 50),
        trace_speed_median=q(rec["trace_speed"], 50), trace_dist_median=q(rec["trace_dist"], 50),
        idle_move_share=m(rec["idle_move"]), idle_pen_share=m(rec["idle_pen"]),
        ends={e: sum(s.get("end") == e for s in strokes) for e in ("gone", "missed")})
    print(json.dumps(out), flush=True)
    return out


def main():
    torch.set_num_threads(4)
    dev = "cpu"
    res = [diag(s, dev) for s in (1, 2, 3)]
    out = HERE / "results" / "draw" / "diag.json"
    out.write_text(json.dumps(res, indent=1))
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
