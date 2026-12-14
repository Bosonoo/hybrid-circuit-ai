"""Where strokes are lost on C3's pixel lanes (a diagnosis; it scores no mark and changes nothing).
Written 14 December 2026 by Claude (an AI assistant made by Anthropic), after T0 showed nine toy-trained networks
and the hand-written controller all covering the same share of each shape (triangles about 0.68, zigzags 0.65).

It runs vision_draw.py's own bench with vision_trace_lean.py's front ends and lanes, driven by CH2's hand-written
controller or by a saved network, and notes for every stroke: which tenths of its path were covered, whether the pen
lifted at the end, and, when it did not, how far along the path the hand had got, how near that is to a sharp turn,
and what the lanes showed at the last tick.

What-if switches replace one thing the front ends say by the canvas's own truth, to see how much of the loss it
explains. They are a diagnosis only: no network is trained or marked with them.
  --true-finished   "end shown", the path left and "press here again" come from the canvas's own progress
  --true-start K    for the first K pen-down ticks of a stroke the "which way" lanes are the teacher's direction
  --true-way        the "which way" lanes are the teacher's direction on every pen-down tick

usage (from lane_bench/):
  python -I -B -u c3_diag.py                        (the hand-written controller)
  python -I -B -u c3_diag.py --arm G --seed 1 --toy (CH2's network, never trained on pixels)
  python -I -B -u c3_diag.py --arm LB --seed 1      (trained on pixels)
  python -I -B -u c3_diag.py --variant b            (the same on C3b's lanes: vision_trace_lean_b.py)
  python -I -B -u c3_diag.py --variant c            (the same on C3c's lanes: vision_trace_lean_c.py)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_trace_lean as vt  # noqa: E402  (C3: front ends, lanes; unchanged)

vd, tt = vt.vd, vt.tt
SHARP = np.radians(30.0)            # a turn of more than this between two legs is a "sharp turn"
NEAR = 4.0                          # px along the path


def sharp_turns(g):
    """Arc lengths of the path's sharp turns."""
    seg = np.diff(g.pts, axis=0)
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    return g.cum[1:-1][turn > SHARP]


def what_if(X, worlds, true_finished, true_start, true_way):
    """Overwrite parts of the lanes with the canvas's own truth (see the switches above)."""
    for b, w in enumerate(worlds):
        g = w.guide
        if g is None or w.phase != "trace":
            continue
        left = g.L - w.s_prog
        if w.pen:
            w.down_ticks = getattr(w, "down_ticks", 0) + 1
            if X[b, 10] > 0.5:
                if true_finished:
                    X[b, 15], X[b, 16] = (1.0, left / vt.END_PX) if left < vt.END_SHOWN * vt.END_PX else (0.0, 0.0)
                if true_way or w.down_ticks <= true_start:
                    m, v, pn = w.teacher()
                    n = float(np.linalg.norm(v))
                    if m and n > 1e-6:
                        X[b, 11], X[b, 12], X[b, 13], X[b, 14] = tt._split(v / n)
        elif true_finished:
            near = float(np.linalg.norm(g.dense - w.pos, axis=1).min()) <= vt.NEAR_PX
            X[b, 4] = float(near and left > vt.DONE_PX)          # the pen came up in mid-stroke: press here again
            X[b, 5:9] = 0.0
    for w in worlds:
        if w.guide is None or w.phase == "approach":
            w.down_ticks = 0
    return np.clip(X, 0.0, 1.0)


def run(drive, B, T=1500, seed=7, true_finished=False, true_start=0, true_way=False):
    """The bench, with a note kept for every stroke. drive(X) -> (move, velocity, pen) from the lanes."""
    recs, order = {}, []

    def watching(frames, on, off, worlds):
        X = vt.lanes(frames, on, off, worlds)
        if true_finished or true_start or true_way:
            X = what_if(X, worlds, true_finished, true_start, true_way)
        eye = torch.from_numpy(vt.ve.fovea(frames, [w.pos for w in worlds]))   # the front ends' own words, again
        with torch.no_grad():
            fs = vt.FOVEA.spot(eye)[0].numpy()
            _, here, left, fin, stage = vt.WAY(eye)
        here, left, fin, stage = here.numpy() > 0, left.numpy() * vt.END_PX, fin.numpy() > 0, stage.numpy() > 0
        for b, w in enumerate(worlds):
            g = w.guide
            if g is None:
                continue
            r = recs.get(id(g))
            if r is None:
                r = recs[id(g)] = dict(kind=w.kind, guide=g, runs=[[]], done=False, pressed=False, last=None,
                                       lifts=0, why=[], told=None)
                order.append(r)
            if w.phase == "done":
                r["done"] = True
                continue
            r["pressed"] = r["pressed"] or w.phase == "trace"
            if w.pen:
                r["runs"][-1].append(w.pos.copy())
                r["down"] = r.get("down", 0) + 1
                if r["down"] == 5:                            # five ticks into the ink: which part of the path is it on?
                    r["early"] = g.nearest(w.pos, 0.0, g.L)[0] / g.L
            elif r["runs"][-1]:
                r["runs"].append([])
                r["lifts"] += 1
                if r["told"] is not None:                    # what the lanes showed on the tick the pen was lifted
                    r["why"].append(r["told"])
            r["told"] = None
            if w.pen:
                r["told"] = ("no path lane" if X[b, 10] < 0.5 else
                             "finished" if (X[b, 15] > 0.5 and X[b, 16] * vt.END_PX <= 1.0) else "other")
                r["told_s"] = float(w.s_prog)
            r["last"] = dict(pen=bool(w.pen), s=float(w.s_prog), press=bool(X[b, 4] > 0.5), path=bool(X[b, 10] > 0.5),
                             end=bool(X[b, 15] > 0.5), off=float(g.nearest(w.pos, 0.0, g.L)[1]),
                             here=bool(here[b]), fin=bool(fin[b]), left=float(left[b]), stage=bool(stage[b]),
                             square=bool(fs[b] > 0.5), d_start=float(np.linalg.norm(w.pos - g.start)),
                             d_end=float(np.linalg.norm(w.pos - g.end)),
                             d_at=float(np.linalg.norm(w.pos - g.at(w.s_prog)[0])), true_left=float(g.L - w.s_prog))
        return drive(X)

    res = vd.run_bench(watching, B=B, T=T, seed=seed)
    return order, res


def covered(r):
    """For each dense point of the guide: is it within 1.5 px of the ink (vision_draw.py's coverage)?"""
    g = r["guide"]
    segs = [vd.seg_samples(a, b) for run_ in r["runs"] for a, b in zip(run_[:-1], run_[1:])]
    if not segs:
        return np.zeros(len(g.dense), dtype=bool)
    return vd._min_dist(g.dense, np.concatenate(segs, 0)) <= 1.5


def report(order, res, title):
    pct = lambda n, d: f"{100.0 * n / d:5.1f}" if d else "    -"  # noqa: E731
    L = [title, f"bench: {res['strokes']} strokes, started {res['started_pct']}%, median coverage "
         f"{res['coverage_median']}, started and finished {res['start_and_finish_pct']}%", "",
         "Share of each tenth of the path that was covered (first tenth ... last tenth), all strokes of the shape:"]
    for k in vd.SHAPES:
        ks = [r for r in order if r["kind"] == k and r["last"] is not None]
        if not ks:
            continue
        prof = np.mean([[c.mean() for c in np.array_split(covered(r), 10)] for r in ks], 0)
        L.append(f"  {k:8s} n={len(ks):3d}  " + " ".join(f"{v:4.2f}" for v in prof))
    L += ["", "Strokes whose pen did not lift at the end. 'at a turn': the hand's progress stopped within 4 px (along "
          "the path) of a sharp turn. 'at the end': within 3 px of the end.",
          f"  {'shape':8s} {'n':>4s} {'lifted at end %':>15s} {'not: n':>6s} {'never pressed %':>15s} "
          f"{'stopped at, median share of path':>32s} {'at a turn %':>11s} {'at the end %':>12s} "
          f"{'pen lifts a stroke':>18s}"]
    last = dict(up_nothing=0, up_press=0, down_path=0, down_nopath=0)
    n_last, off_path = 0, []
    for k in vd.SHAPES:
        ks = [r for r in order if r["kind"] == k and r["last"] is not None]
        un = [r for r in ks if not r["done"]]
        pr = [r for r in un if r["pressed"]]
        turn, end, share = 0, 0, []
        for r in pr:
            g, s = r["guide"], r["last"]["s"]
            share.append(s / g.L)
            st = sharp_turns(g)
            turn += int(len(st) > 0 and float(np.min(np.abs(st - s))) <= NEAR)
            end += int(s >= g.L - 3.0)
            la = r["last"]
            key = ("down_" + ("path" if la["path"] else "nopath")) if la["pen"] else (
                "up_" + ("press" if la["press"] else "nothing"))
            last[key] += 1
            n_last += 1
            off_path.append(la["off"])
        L.append(f"  {k:8s} {len(ks):4d} {pct(len(ks) - len(un), len(ks)):>15s} {len(un):6d} "
                 f"{pct(len(un) - len(pr), len(un)):>15s} "
                 f"{(f'{np.median(share):.2f}' if share else '-'):>32s} {pct(turn, len(pr)):>11s} "
                 f"{pct(end, len(pr)):>12s} {np.mean([r['lifts'] for r in ks]):18.2f}")
    L += ["", f"What the lanes showed at the last tick of those {n_last} strokes (pressed, pen never lifted at the "
          f"end):", "  " + ", ".join(f"{k.replace('_', ' ')} {pct(v, n_last).strip()}%" for k, v in last.items())
          + (f"; the hand was {np.median(off_path):.1f} px from the path in the median" if off_path else "")]
    st = [r["last"] for r in order if r["last"] is not None and not r["done"] and r["pressed"]]
    if st:
        sh = lambda key: pct(sum(bool(x[key]) for x in st), len(st)).strip()  # noqa: E731
        md = lambda key: float(np.median([x[key] for x in st]))  # noqa: E731
        L += ["What the front ends themselves said at that last tick:",
              f"  WAY: guide under the pen {sh('here')}%, finished {sh('fin')}%, a guide in view {sh('stage')}%, path "
              f"left read as {md('left'):.1f} px in the median (truly {md('true_left'):.1f} px); the fovea front end: "
              f"a square in view {sh('square')}%",
              f"  the hand was {md('d_at'):.1f} px from where its progress stood, {md('d_start'):.1f} px from the "
              f"stroke's start and {md('d_end'):.1f} px from its end (medians)"]
    L += ["", "The start of each stroke, and the strokes that did not end properly. 'set off along the end': five "
          "ticks into its ink the hand was on the last half of the path, not the first.",
          f"  {'shape':8s} {'pressed':>7s} {'set off along the end %':>23s} {'of those, lifted at end %':>25s} "
          f"{'not lifted at end: median coverage':>34s} {'stood within the first 15% of the path %':>40s}"]
    for k in vd.SHAPES:
        ks = [r for r in order if r["kind"] == k and r["last"] is not None and r["pressed"]]
        back = [r for r in ks if r.get("early", 0.0) > 0.5]
        un = [r for r in ks if not r["done"]]
        cov = [float(covered(r).mean()) for r in un]
        L.append(f"  {k:8s} {len(ks):7d} {pct(len(back), len(ks)):>23s} "
                 f"{pct(sum(r['done'] for r in back), len(back)):>25s} "
                 f"{(f'{np.median(cov):.2f}' if cov else '-'):>34s} "
                 f"{pct(sum(r['last']['s'] <= 0.15 * r['guide'].L for r in un), len(un)):>40s}")
    L += ["", "Where the progress of the strokes that did not end properly stood at the last tick, as tenths of the "
          "path (first tenth ... last tenth, counts): those that set off along the beginning | along the end"]
    for k in vd.SHAPES:
        un = [r for r in order if r["kind"] == k and r["last"] is not None and r["pressed"] and not r["done"]]
        if un:
            hist = lambda rs: " ".join(f"{int(c):2d}" for c in np.histogram(  # noqa: E731
                [min(r["last"]["s"] / r["guide"].L, 0.999) for r in rs], bins=10, range=(0.0, 1.0))[0])
            L.append(f"  {k:8s} " + hist([r for r in un if r.get("early", 0.0) <= 0.5]) + "  |  "
                     + hist([r for r in un if r.get("early", 0.0) > 0.5]))
    why = [c for r in order for c in r["why"]]
    if why:
        L += [f"What the lanes showed on the tick the pen was lifted in mid-stroke ({len(why)} lifts): "
              + ", ".join(f"{k} {pct(why.count(k), len(why)).strip()}%" for k in ("no path lane", "finished", "other"))]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=tt.ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--streams", type=int, default=100)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--true-finished", action="store_true")
    ap.add_argument("--true-start", type=int, default=0)
    ap.add_argument("--true-way", action="store_true")
    ap.add_argument("--variant", choices=["", "b", "c"], default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.variant == "b":
        import vision_trace_lean_b  # noqa: F401  (C3b: points vision_trace_lean at its lanes, files and folder)
    elif a.variant == "c":
        import vision_trace_lean_c  # noqa: F401  (C3c: the same with WAY2 for WAY)
    vt.load_fronts()
    B = a.streams
    if a.arm is None:
        drive, name = tt.hand_policy(B), "hand"
        title = "CH2's hand-written controller on C3's pixel lanes"
    else:
        net = tt.make(a.arm, a.seed)
        path = tt.ckpt(a.arm, a.seed) if a.toy else vt.ckpt(a.arm, a.seed)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
        net.eval()
        h, P = [net.start(B)], net.prepare()

        @torch.no_grad()
        def drive(X):
            lmp, vv, h[0] = net.tick(torch.from_numpy(X), h[0], P)
            return (lmp[:, 0] > 0).numpy(), vv.double().numpy(), (lmp[:, 1] > 0).numpy()
        name = f"{'toy' if a.toy else 'pix'}_{a.arm}_s{a.seed}"
        title = (f"{a.arm} seed {a.seed}, " + ("trained on the toy only (CH2)" if a.toy else "trained on pixels")
                 + ", on C3's pixel lanes")
    if a.variant:
        title = title.replace("C3's pixel lanes", f"C3{a.variant}'s pixel lanes")
    sw = ("_truefinished" if a.true_finished else "") + (f"_truestart{a.true_start}" if a.true_start else "") + (
        "_trueway" if a.true_way else "")
    if sw:
        title += "; WHAT IF: " + ", ".join(x for x in (
            "finished and the path left from the canvas" if a.true_finished else "",
            f"the teacher's direction for the first {a.true_start} pen-down ticks" if a.true_start else "",
            "the teacher's direction on every pen-down tick" if a.true_way else "") if x)
    order, res = run(drive, B, true_finished=a.true_finished, true_start=a.true_start, true_way=a.true_way)
    text = report(order, res, f"c3_diag.py: {title}; {B} streams of 1,500 ticks, bench seed 7")
    done = {k: [r["done"] for r in order if r["kind"] == k and r["last"] is not None] for k in vd.SHAPES}
    text += (f"\nSUMMARY {name}{sw}: started {res['started_pct']}%, coverage {res['coverage_median']}, started and "
             f"finished {res['start_and_finish_pct']}%; lifted at the end, by shape: "
             + ", ".join(f"{k} {100.0 * np.mean(v):.0f}%" for k, v in done.items() if v)
             + "; median coverage by shape: "
             + ", ".join(f"{k} {res['by_shape'][k]['coverage']}" for k in vd.SHAPES) + "\n")
    out = vt.OUT / "diag" / f"{name}{sw}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
