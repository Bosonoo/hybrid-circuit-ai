"""CH3: the circuit hand draws a named shape with nothing to follow (14 December 2026).
Marks and predictions, written before this script: pass_marks_ch3_circuit_draw_from_wish.txt.

V10's canvas logic through CH2's script (hand_trace_toy.py, unchanged), with plain shapes: each stroke is fixed by its
kind, one size, one direction and one hand. The wished stroke is never shown. The network gets 29 lanes (see
Streams.observe): the hand, the start while it waits for its first press, the pen, the wish, and the hand's place
measured from the stroke's start. No lane says which way to go or that the end is near.
Networks: CH2's (hand_toy.py's with a pen output), on the 29 lanes.
  G    a GRU        L0   the layered circuit, one gate a lane        LB   L0 with receptor banks
Practice: CH2's own train(), which is pointed at this world and these networks below. Test: V10's bench with plain
shapes (200 streams of 1,500 ticks, bench seed 7), scored by vision_draw.py's stroke_metrics plus coverage at 3 px.
Processors only. Networks are saved beside the repository.

usage (from lane_bench/):
  python -I -B -u hand_wish_toy.py check
  python -I -B -u hand_wish_toy.py run --arm G|L0|LB --seed 1 [--updates 1500]
  python -I -B -u hand_wish_toy.py digest
  python -I -B -u hand_wish_toy.py show --arm LB --seed 1        (a picture, as SVG text, of strokes it drew)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hand_toy as ht  # noqa: E402  (CH1's networks)
import layered as ly  # noqa: E402
import vision_draw as vd  # noqa: E402  (V10's canvas, teacher and scoring)
import hand_trace_toy as tt  # noqa: E402  (CH2: its practice and its pen output; sets V10b's press and no screen)

OUT = HERE / "results" / "hand_wish_toy"
WORLD = "WISH"
ARMS = ("G", "L0", "LB")
S, VMAX = vd.S, vd.VMAX
N_LANES = 29
SIZE_PX, PLACE_PX = 48.0, 64.0                  # the size lane is s / 48; the place lanes are pixels / 64
OFF_SD = tt.PRESS_SD                            # lanes 5-8 and 25-28 are off by this much an axis, a tick (0.3 px)
SIZES = dict(line=(16.0, 48.0), arc=(8.0, 20.0), ring=(8.0, 20.0), corner=(12.0, 30.0), square=(12.0, 28.0),
             triangle=(14.0, 30.0), zigzag=(8.0, 16.0))
ZIG = math.radians(55.0)
D_MARKS = tt.D_MARKS
FIRST, RERUN = 1500, 4500                       # updates: the first run, and the one declared rerun
_TAG = ""                                       # "_u4500" while the rerun trains, so its networks get their own files


# ------------------------------------------------------------------------------------ plain shapes
def plain_shape(kind, s, a, sgn):
    """An open polyline (n, 2), not yet placed, fixed by its kind, size s, direction a and hand sgn."""
    rot = vd._rot
    if kind == "line":
        pts = [np.zeros(2), s * rot(a)]
    elif kind in ("arc", "ring"):
        sweep = math.pi if kind == "arc" else math.radians(330.0)
        n = max(8, int(sweep * s / 2.0))
        ang = a + sgn * np.linspace(0.0, sweep, n + 1)
        pts = list(np.stack([s * np.cos(ang), s * np.sin(ang)], 1))
    elif kind == "corner":
        p1 = s * rot(a)
        pts = [np.zeros(2), p1, p1 + s * rot(a + sgn * math.pi / 2)]
    elif kind == "square":
        u, v = rot(a), sgn * rot(a + math.pi / 2)
        pts = [np.zeros(2), s * u, s * u + s * v, s * v, 0.25 * s * v]
    elif kind == "triangle":
        r = s / math.sqrt(3.0)
        vs = [r * rot(a + sgn * k * 2 * math.pi / 3) for k in range(3)]
        pts = [vs[0], vs[1], vs[2], vs[2] + 0.85 * (vs[0] - vs[2])]
    else:                                                 # zigzag
        p = np.zeros(2)
        pts = [p]
        for k in range(4):
            p = p + s * rot(a + ZIG * (1 if k % 2 == 0 else -1) * sgn)
            pts.append(p)
    return np.array(pts, dtype=np.float64)


def place_plain(rng, kind):
    """(the placed path, the wish that fixes it: shape number, size, direction, hand)."""
    a = rng.uniform(0, 2 * math.pi)
    sgn = 1.0 if rng.random() < 0.5 else -1.0
    s = rng.uniform(*SIZES[kind])
    pts = plain_shape(kind, s, a, sgn)
    lo, hi = pts.min(0), pts.max(0)
    room = (S - 17.0) - (hi - lo)
    off = 8.0 + rng.uniform(0, 1, 2) * np.maximum(room, 0.0) - lo
    return vd.Path_(pts + off), (vd.SHAPES.index(kind), float(s), float(a), sgn)


class PlainWorld(vd.DrawWorld):
    """V10's canvas with plain shapes, every shape equally often (the bench)."""
    MIX = None

    def power_on(self):
        super().power_on()
        self.wish = None

    def _new_guide(self):
        r = self.rng
        k = int(r.integers(0, len(vd.SHAPES))) if self.MIX is None else int(r.choice(len(vd.SHAPES), p=self.MIX))
        self.kind = vd.SHAPES[k]
        self.guide, self.wish = place_plain(r, self.kind)
        self.phase, self.react, self.since, self.s_prog = "approach", int(r.integers(10, 16)), 0, 0.0

    def _clear(self, event):
        super()._clear(event)
        self.wish = None


class PracticeWorld(PlainWorld):
    """The same with V10d's practice mix (lines 4%, each other shape 16%)."""
    MIX = tt.SHAPE_P


# ------------------------------------------------------------------------------------ the lanes
class Streams:
    """B canvases and their 29 lanes."""

    def __init__(self, worlds, noise_seed, exact=False):
        self.worlds, self.B, self.exact = worlds, len(worlds), exact
        self.r = np.random.default_rng(noise_seed)

    def observe(self):
        """(lanes (B, 29), and the teacher's move, velocity and pen for each stream's state)."""
        B, r = self.B, self.r
        X = np.zeros((B, N_LANES), dtype=np.float32)
        mv, pn, vel = np.zeros(B, dtype=np.float32), np.zeros(B, dtype=np.float32), np.zeros((B, 2), dtype=np.float32)
        z = np.zeros((B, 2)) if self.exact else r.normal(0.0, 1.0, (B, 2))
        for b, w in enumerate(self.worlds):
            m, v, p = w.teacher()
            mv[b], vel[b], pn[b] = m, v, p
            x = X[b]
            hx, hy = w.pos[0] / S, w.pos[1] / S
            x[0], x[1], x[2], x[3], x[9] = hx, hy, 1.0 - hx, 1.0 - hy, float(w.pen)
            g = w.guide
            if g is None or w.phase not in ("approach", "trace"):
                continue
            k, s, a, sgn = w.wish
            x[10] = 1.0                                      # the wish
            x[11 + k] = 1.0
            x[18] = s / SIZE_PX
            x[19], x[20], x[21], x[22] = tt._split((math.cos(a), math.sin(a)))
            x[23 if sgn > 0 else 24] = 1.0
            if w.phase == "approach":                        # the start is shown until its first press
                x[4] = 1.0
                x[5], x[6], x[7], x[8] = tt._split((g.start - w.pos + OFF_SD * z[b]) / S)
            else:                                            # the place in the stroke, from the first press on
                x[25], x[26], x[27], x[28] = tt._split((w.pos - g.start + OFF_SD * z[b]) / PLACE_PX)
        return np.clip(X, 0.0, 1.0), mv, vel, pn


# ------------------------------------------------------------------------------------ the networks
_lanes_of, _level_lanes = ht.lanes_of, ht.level_lanes         # CH2's, which know TRACE and CH1's worlds
LEVELS = ([0, 1, 2, 3, 18, 19, 20, 21, 22, 25, 26, 27, 28], [5, 6, 7, 8], [0.5 * 2 ** k / S for k in range(ht.KB)])
ht.lanes_of = lambda w: N_LANES if w == WORLD else _lanes_of(w)  # noqa: E731
ht.level_lanes = lambda w: LEVELS if w == WORLD else _level_lanes(w)  # noqa: E731
ht.GRU_H[WORLD] = 192
ht.W_OF[(WORLD, "L0")] = 66


class WishGRU(tt.TraceGRU):
    """CH2's GRU (move, velocity, pen) on the 29 lanes."""

    def __init__(self, seed):
        ht.ToyGRU.__init__(self, WORLD, seed)
        self.head = nn.Linear(ht.GRU_H[WORLD], 4)


class WishCircuit(tt.TraceCircuit):
    """CH2's circuit (two more output nodes for the pen) on the 29 lanes."""

    def __init__(self, arm, seed):
        ht.HandCircuit.__init__(self, WORLD, arm, seed)
        kw = dict(rise_only_first=self.NR, log_cap=True, cap_hi=2.0)
        self.Lout = ly.ConductanceLayer(self.Lout.d_in, 8, 2, seed + 9, torch.device("cpu"), **kw)
        self._scale_init(self.Lout, 22.0 if self.bank else 3.0, torch.Generator().manual_seed(seed * 53 + 11))
        self.STATE = self.NC + sum(self.widths) + 8


def make(arm, seed):
    return WishGRU(seed) if arm == "G" else WishCircuit(arm, seed)


def ckpt(arm, seed):
    return vd.WORK / f"wish_toy_{arm}_s{seed}{_TAG}.pt"


# CH2's practice, unchanged, pointed at this world, these lanes and these networks.
tt.N_LANES, tt.make, tt.ckpt, tt.Streams, tt.MixWorld = N_LANES, make, ckpt, Streams, PracticeWorld


# ------------------------------------------------------------------------------------ the test (V10's bench)
def hand_policy(B):
    """A hand-written controller that sees only the lanes (selftest 2). It rebuilds the path from the wish lanes,
    keeps its progress along it from the place lanes as V10's canvas does, and follows V10's law."""
    wait = np.zeros(B, dtype=np.int64)
    memo = [None] * B                                        # [the wish as read, the path from its start, progress]

    def policy(X):
        X = X.astype(np.float64)
        mv, pen, v = np.zeros(B, dtype=bool), np.zeros(B, dtype=bool), np.zeros((B, 2))
        for b in range(B):
            x = X[b]
            if x[10] < 0.5:
                wait[b], memo[b] = 0, None
                continue
            wait[b] += 1
            if x[4] > 0.5:                                   # the start is shown: wait, go, press
                d = np.array([x[5] - x[6], x[7] - x[8]]) * S
                if wait[b] > 12:
                    if float(np.linalg.norm(d)) <= vd.STOP:
                        pen[b] = True
                    else:
                        vv = d * vd.GAIN
                        v[b] = vv * min(1.0, VMAX / max(float(np.linalg.norm(vv)), 1e-9))
                        mv[b] = True
                continue
            key = tuple(np.round(x[11:25], 6))
            if memo[b] is None or memo[b][0] != key:
                sgn = 1.0 if x[23] > 0.5 else -1.0
                pts = plain_shape(vd.SHAPES[int(np.argmax(x[11:18]))], x[18] * SIZE_PX,
                                  math.atan2(x[21] - x[22], x[19] - x[20]), sgn)
                memo[b] = [key, vd.Path_(pts - pts[0]), 0.0]
            path = memo[b][1]
            p = np.array([x[25] - x[26], x[27] - x[28]]) * PLACE_PX
            sp = max(memo[b][2], path.nearest(p, memo[b][2] - 2.0, memo[b][2] + 6.0)[0])
            memo[b][2] = sp
            if sp >= path.L - 1.0 and float(np.linalg.norm(path.end - p)) <= 1.0:
                continue                                     # the end: lift
            pen[b] = True
            d = path.at(min(sp + vd.LOOK, path.L))[0] - p
            dist = float(np.linalg.norm(d))
            if dist >= 1e-9:
                v[b] = d if (sp + vd.LOOK >= path.L and dist <= vd.DRAW_V) else d * (vd.DRAW_V / dist)
                mv[b] = True
        return mv, v, pen
    return policy


def stroke_metrics(st):
    """vision_draw.py's own measures, plus the wished path's share within 3 px of the ink."""
    m = vd.stroke_metrics(st)
    cov3 = 0.0
    if st["segs"]:
        q = np.concatenate([vd.seg_samples(a, b) for a, b in st["segs"]], 0)
        cov3 = float((vd._min_dist(st["guide"].dense, q) <= 3.0).mean())
    m["coverage3"] = cov3
    m["made"] = bool(st["lifted_end"] and cov3 >= 0.8)
    return m


def summarize(strokes, stretches):
    res = vd.summarize(strokes, stretches)
    med = lambda xs: round(float(np.median(xs)), 4) if xs else None  # noqa: E731
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    res["coverage3_median"] = med([s["coverage3"] for s in strokes])
    res["made_pct"] = pct(sum(s["made"] for s in strokes), len(strokes))
    res["start_and_made_pct"] = pct(sum(s["started"] and s["made"] for s in strokes), len(strokes))
    for k in vd.SHAPES:
        ks = [s for s in strokes if s["kind"] == k]
        res["by_shape"][k]["coverage3"] = med([s["coverage3"] for s in ks])
        res["by_shape"][k]["start_made_pct"] = pct(sum(s["started"] and s["made"] for s in ks), len(ks))
    return res


def bench(net=None, B=200, T=1500, seed=7, mode="net", keep=None):
    """V10's run_bench without the screen, on plain shapes. mode: net, teacher (exact lanes; its own answers drive)
    or hand. keep: a list that gets each finished stroke's record (for the picture)."""
    worlds = [PlainWorld(np.random.default_rng([seed, 98, b])) for b in range(B)]
    st = Streams(worlds, [seed, 97], exact=(mode == "teacher"))
    strokes, cur, stretches = [], [None] * B, []
    quiet = [dict(pen=False, move=False) for _ in range(B)]
    cosines, ratios = [], []
    h, P, pol = None, None, None
    if mode == "net":
        h, P = net.start(B), net.prepare()
    elif mode == "hand":
        pol = hand_policy(B)

    def close(c):
        m = stroke_metrics(c)
        strokes.append(m)
        if keep is not None:
            keep.append(dict(kind=c["kind"], wished=c["guide"].pts.copy(), trace=np.array(c["trace"]), m=m))

    for t in range(T):
        X, tm, tv, tp = st.observe()
        if mode == "teacher":
            mv, v, pen = tm > 0.5, tv.astype(np.float64), tp > 0.5
        elif mode == "hand":
            mv, v, pen = pol(X)
        else:
            with torch.no_grad():
                lmp, vv, h = net.tick(torch.from_numpy(X), h, P)
            mv, pen, v = (lmp[:, 0] > 0).numpy(), (lmp[:, 1] > 0).numpy(), vv.double().numpy()
        for b, w in enumerate(worlds):
            q = quiet[b]
            if q is not None:
                q["pen"] = q["pen"] or bool(pen[b])
                q["move"] = q["move"] or bool(mv[b])
            if w.phase == "trace" and w.pen and tm[b] > 0.5 and mv[b]:   # drawing: aim and speed against the teacher's
                nt, nn_ = float(np.linalg.norm(tv[b])), float(np.linalg.norm(v[b]))
                if nt > 1e-6 and nn_ > 1e-6:
                    cosines.append(float(np.dot(tv[b], v[b])) / (nt * nn_))
                    ratios.append(min(nn_, VMAX) / nt)
            before = w.pos.copy()
            w.step(bool(mv[b]), v[b], bool(pen[b]), practice=False)
            c = cur[b]
            if c is not None and w.guide is not None:
                if w.pen:
                    c["segs"].append((before, w.pos.copy()))
                    c["trace"].append(w.pos.copy())
                    if c["first_press"] is None:
                        c["first_press"] = w.pos.copy()
                if w.event == "lifted_end":
                    c["lifted_end"] = True
                    c["ms"] = (t + 1 - c["t0"]) * 20
            if w.event == "guide":
                if q is not None:
                    stretches.append(q)
                quiet[b] = None
                cur[b] = dict(guide=w.guide, kind=w.kind, t0=t + 1, segs=[], trace=[], first_press=None,
                              lifted_end=False, ms=None)
            elif w.event in ("gone", "missed"):
                if cur[b] is not None:
                    close(cur[b])
                cur[b] = None
                quiet[b] = dict(pen=False, move=False)
    for b in range(B):
        if cur[b] is not None and cur[b]["lifted_end"]:
            close(cur[b])
        if quiet[b] is not None:
            stretches.append(quiet[b])
    res = summarize(strokes, stretches)
    res["draw_cos_median"] = round(float(np.median(cosines)), 4) if cosines else None
    res["draw_speed_ratio_median"] = round(float(np.median(ratios)), 4) if ratios else None
    res["draw_ticks"] = len(cosines)
    return res


def marks(res):
    """V10's D0-D3 (strict), and the pass marks' own conditions at 3 px, for one test."""
    ge = lambda v, x: v is not None and v >= x  # noqa: E731
    le = lambda v, x: v is not None and v <= x  # noqa: E731
    m = tt.marks(res)
    v = ge(res["started_pct"], 90.0) and ge(res["coverage3_median"], 0.90) and ge(res["start_and_made_pct"], 80.0)
    m.update(V=v, I=v and le(res["stray_median"], 0.10) and ge(res["quiet_pen_pct"], 95.0),
             every_shape3=all(ge(res["by_shape"][k]["coverage3"], 0.90) for k in vd.SHAPES))
    return m


def _level(g, c):
    """Mark L for one seed: a circuit's test c against the GRU's g."""
    keys = ("started_pct", "start_and_made_pct", "coverage3_median", "accuracy_median_px")
    if any(g[k] is None or c[k] is None for k in keys):
        return False
    return (g["started_pct"] - c["started_pct"] <= 5.0
            and g["start_and_made_pct"] - c["start_and_made_pct"] <= 5.0
            and g["coverage3_median"] - c["coverage3_median"] <= 0.05
            and c["accuracy_median_px"] - g["accuracy_median_px"] <= 0.3)


def result_path(arm, seed, updates):
    return OUT / f"{arm}_s{seed}{'' if updates == FIRST else f'_u{updates}'}.json"


def load(arm, seed, updates):
    global _TAG
    _TAG = "" if updates == FIRST else f"_u{updates}"
    net = make(arm, seed)
    net.load_state_dict(torch.load(ckpt(arm, seed), map_location="cpu")["model"])
    return net.eval()


def run(arm, seed, updates):
    global _TAG
    _TAG = "" if updates == FIRST else f"_u{updates}"
    net, log, secs = tt.train(arm, seed, updates)
    net.eval()
    t0 = time.perf_counter()
    res = bench(net)
    OUT.mkdir(parents=True, exist_ok=True)
    path = result_path(arm, seed, updates)
    path.write_text(json.dumps(dict(arm=arm, seed=seed, trainable=net.trainable(), lanes=N_LANES, updates=updates,
                                    streams=tt.B_TRAIN, ticks=tt.T_TRAIN, seconds=secs,
                                    test_seconds=round(time.perf_counter() - t0, 1), torch=torch.__version__,
                                    test=res, marks=marks(res), log=log), indent=1))
    print(f"trained in {secs:.0f} s; test: {json.dumps({k: v for k, v in res.items() if k != 'by_shape'})}\n"
          f"marks: {json.dumps(marks(res))}\nwrote {path.name}", flush=True)


def digest():
    f = lambda v, w, n=2: f"{v:{w}.{n}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
    L = ["CH3 (hand_wish_toy.py; pass_marks_ch3_circuit_draw_from_wish.txt): the circuit hand draws a named shape "
         "with nothing to follow.", "V10's bench with plain shapes, without the screen: 200 streams of 1,500 ticks, "
         "bench seed 7. cov3: the wished path's share within 3 px of the ink; cov: within 1.5 px.", "",
         f"{'arm':3s} {'seed':>4s} {'updates':>7s} {'trainable':>9s} {'strokes':>7s} {'started%':>8s} {'cov3':>6s} "
         f"{'cov':>6s} {'acc px':>7s} {'stray':>6s} {'st+made%':>8s} {'st+fin%':>7s} {'pen up%':>7s} {'aim cos':>7s} "
         f"{'speed':>6s} {'V':>2s} {'I':>2s} {'shapes3':>7s} {'D0 D1 D2 D3':>11s}"]
    got = {}
    for p in sorted(OUT.glob("*_s*.json")):
        d = json.loads(p.read_text())
        r, m = d["test"], d["marks"]
        got[(d["updates"], d["arm"], d["seed"])] = d
        L.append(f"{d['arm']:3s} {d['seed']:4d} {d['updates']:7d} {d['trainable']:9,d} {r['strokes']:7d} "
                 f"{f(r['started_pct'], 8)} {f(r['coverage3_median'], 6, 3)} {f(r['coverage_median'], 6, 3)} "
                 f"{f(r['accuracy_median_px'], 7, 3)} {f(r['stray_median'], 6, 3)} {f(r['start_and_made_pct'], 8)} "
                 f"{f(r['start_and_finish_pct'], 7)} {f(r['quiet_pen_pct'], 7)} {f(r['draw_cos_median'], 7, 3)} "
                 f"{f(r['draw_speed_ratio_median'], 6, 3)} {'Y' if m['V'] else 'n':>2s} {'Y' if m['I'] else 'n':>2s} "
                 f"{'Y' if m['every_shape3'] else 'n':>7s} {' '.join('Y ' if m[k] else 'n ' for k in D_MARKS):>11s}")
    L += ["", "By shape (" + ", ".join(vd.SHAPES) + "): median cov3, then started and made %"]
    for (u, arm, seed), d in sorted(got.items()):
        bs = d["test"]["by_shape"]
        L.append(f"  {arm:3s} s{seed} u{u}: " + "  ".join(f(bs[k]["coverage3"], 5, 2) for k in vd.SHAPES)
                 + "   |  " + "  ".join(f(bs[k]["start_made_pct"], 5, 1) for k in vd.SHAPES))
    seeds = (1, 2, 3)
    done = [u for u in (FIRST, RERUN) if all((u, a, s) in got for a in ARMS for s in seeds)]
    for u in done:
        ok = lambda a, k: [bool(got[(u, a, s)]["marks"][k]) for s in seeds]  # noqa: E731
        T_ = lambda a, k: [got[(u, a, s)]["test"][k] for s in seeds]  # noqa: E731
        strict = lambda a: [all(got[(u, a, s)]["marks"][k] for k in D_MARKS) for s in seeds]  # noqa: E731
        counts = u == done[-1]
        L += ["", f"MARKS at {u} updates (each on every one of seeds 1-3)"
              + ("" if counts else ": the first run; the marks are read on the rerun")]
        L.append(f"  V   G starts 90%, median cov3 0.90, starts and makes 80%: {'PASS' if all(ok('G', 'V')) else 'FAIL'} "
                 f"{ok('G', 'V')}")
        for a in ARMS:
            L.append(f"  {a:3s} V-conditions {ok(a, 'V')}  I-conditions {ok(a, 'I')}  every shape at 3 px "
                     f"{ok(a, 'every_shape3')}  strict D0-D3 {strict(a)}")
        i_arms = [a for a in ("L0", "LB") if all(ok(a, "I"))]
        L.append(f"  I   one circuit arm draws from the wish: {'PASS (' + ', '.join(i_arms) + ')' if i_arms else 'FAIL'}")
        e_arms = [a for a in i_arms if all(ok(a, "every_shape3"))]
        L.append("  E   every shape at 0.90 for that arm: " + ("PASS (" + ", ".join(e_arms) + ")" if e_arms else "FAIL"))
        s_arms = [a for a in i_arms if all(strict(a))]
        L.append("  S   that arm passes V10's own D0-D3: " + ("PASS (" + ", ".join(s_arms) + ")" if s_arms else "FAIL"))
        lv = {a: [_level(got[(u, "G", s)]["test"], got[(u, a, s)]["test"]) for s in seeds] for a in ("L0", "LB")}
        best = max(("L0", "LB"), key=lambda a: sum(v or 0.0 for v in T_(a, "start_and_made_pct")))
        L.append(f"  L   the better circuit arm ({best}) level with G: {'PASS' if all(lv[best]) else 'FAIL'} "
                 f"{lv[best]}  (L0 {lv['L0']}, LB {lv['LB']})")
        if u == FIRST:
            v_ok, i_ok = all(ok("G", "V")), bool(i_arms)
            low = min(v for v in T_("G", "coverage3_median") if v is not None) if any(
                v is not None for v in T_("G", "coverage3_median")) else 0.0
            L.append("  RERUN (declared): " + ("not called for" if v_ok and i_ok else
                                               "not allowed (G's median cov3 under 0.30 on a seed)" if low < 0.30 else
                                               "called for: all nine runs once more at 4,500 updates"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def show(arm, seed, updates, per_kind=3):
    """A picture, as SVG text, of strokes a trained network drew on the bench: the wish in grey, its ink in black."""
    keep = []
    bench(load(arm, seed, updates), B=40, T=1500, seed=7, keep=keep)
    cell, pad = 76, 18
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{7 * cell}" height="{per_kind * cell + pad}" '
           f'viewBox="0 0 {7 * cell} {per_kind * cell + pad}" font-family="sans-serif" font-size="9">',
           '<rect width="100%" height="100%" fill="white"/>']
    pl = lambda a: " ".join(f"{x:.1f},{y:.1f}" for x, y in a)  # noqa: E731
    for i, k in enumerate(vd.SHAPES):
        out.append(f'<text x="{i * cell + cell / 2}" y="11" text-anchor="middle">{k}</text>')
        for j, c in enumerate([c for c in keep if c["kind"] == k][:per_kind]):
            w = c["wished"]
            shift = np.array([i * cell + cell / 2, pad + j * cell + cell / 2]) - 0.5 * (w.min(0) + w.max(0))
            dense = vd.Path_(w).dense[::8]
            out.append(f'<polyline points="{pl(dense + shift)}" fill="none" stroke="#bbbbbb" stroke-width="3"/>')
            if len(c["trace"]) > 1:
                out.append(f'<polyline points="{pl(c["trace"] + shift)}" fill="none" stroke="black" '
                           f'stroke-width="1"/>')
            out.append(f'<text x="{i * cell + 3}" y="{pad + (j + 1) * cell - 3}" fill="#666666">'
                       f'{c["m"]["coverage3"]:.2f}</text>')
    out.append("</svg>")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if updates == FIRST else f"_u{updates}"
    path = OUT / f"drawn_{arm}_s{seed}{tag}.svg"
    path.write_text("\n".join(out) + "\n")
    print(f"wrote {path.name}: {sum(len(o) for o in out):,} characters, "
          f"{min(len([c for c in keep if c['kind'] == k]) for k in vd.SHAPES)}+ strokes a shape to choose from")


# ------------------------------------------------------------------------------------ selftest
def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    brief = lambda r: json.dumps({k: v for k, v in r.items() if k != "by_shape"})  # noqa: E731
    t0 = time.perf_counter()
    r = bench(mode="teacher")
    say("1. the teacher in the loop, exact lanes:", r["started_pct"] == 100.0 and r["start_and_finish_pct"] == 100.0
        and r["coverage_median"] == 1.0, brief(r) + f" ({time.perf_counter() - t0:.0f} s)")
    r = bench(mode="hand")
    m = marks(r)
    say("2. a hand-written controller on the 29 lanes passes D0-D3:", all(m[k] for k in D_MARKS),
        brief(r) + " " + json.dumps(m) + " coverage by shape " + json.dumps({k: r["by_shape"][k]["coverage"]
                                                                              for k in vd.SHAPES}))
    st = Streams([PracticeWorld(np.random.default_rng([41, 22, b])) for b in range(32)], [41, 23])
    net = make("LB", 1)
    X, mv, vel, pn, h = tt.collect(st, net, net.start(32), 400, 0.0, 1.0, np.random.default_rng(5))
    say("3. the lanes stay in 0-1:", X.min() >= 0.0 and X.max() <= 1.0 and X.shape[-1] == N_LANES,
        f"range {X.min():.2f}-{X.max():.2f}; start shown on {100 * X[..., 4].mean():.1f}% of ticks, wish on "
        f"{100 * X[..., 10].mean():.1f}%, place on {100 * (X[..., 25:29].max(-1) > 0).mean():.1f}%, largest place "
        f"lane {X[..., 25:29].max():.2f}, largest size {X[..., 18].max():.2f}; teacher: move {100 * mv.mean():.1f}%, "
        f"pen {100 * pn.mean():.1f}%")
    n = {arm: make(arm, 1).trainable() for arm in ARMS}
    say("4. trainable counts within 10%:", max(n.values()) <= 1.1 * min(n.values()), f"{n}")
    Xw = torch.from_numpy(X[:4, :60])
    for arm in ARMS:
        net = make(arm, 1)
        with torch.no_grad():
            m1, v1, h1 = net(Xw)
            P_, h = net.prepare(), net.start(4)
            ms = []
            for t in range(Xw.shape[1]):
                mm, vv, h = net.tick(Xw[:, t], h, P_)
                ms.append(mm)
            d = float((torch.stack(ms, 1) - m1).abs().max())
        say(f"4. {arm}: one pass equals tick by tick:", d < 1e-4 and tuple(m1.shape) == (4, 60, 2),
            f"(max diff {d:.1e})")
    for arm in ARMS:
        t0 = time.perf_counter()
        tt.train(arm, 1, updates=2, quiet=True, save=False)
        print(f"     5. {arm}: {(time.perf_counter() - t0) / 2:.2f} s an update with the teacher driving", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "digest", "show"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=FIRST)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    if a.cmd == "digest":
        return digest()
    assert a.arm, "pick --arm"
    if a.cmd == "show":
        return show(a.arm, a.seed, a.updates)
    run(a.arm, a.seed, a.updates)


if __name__ == "__main__":
    main()
