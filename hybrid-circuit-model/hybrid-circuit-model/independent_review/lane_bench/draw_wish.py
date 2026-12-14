"""CJ1: do a planner and the tracing hand draw a wished shape with nothing to follow? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cj1_draw_wish.txt (4:02 am Sydney time).

A wish comes on (one of CS3's eight shapes, a start point, a first direction, a leg length). A planner holds the wish
and says the heading of the leg being drawn; hand-written glue turns that heading into CH2's "this way now" lanes
and tells the planner "leg done" from an odometer; a hand draws. Nothing is shown to follow. The wished path is
hidden and only scores the ink.
  planners   O  an oracle (a counter written by hand)     LF  CS3's loop circuit     G  CS3's GRU
  hands      C  CH2's hand-written controller             LB  CH2's circuit with receptor banks     G  CH2's GRU
vision_draw.py, hand_trace_toy.py, hand_toy.py and circuit_plan.py are imported and not edited. Processors only.
Planners are practised here by CS3's own code and kept beside the repository; hands are CH2's saved networks.

usage (from lane_bench/):
  python -I -B -u draw_wish.py check
  python -I -B -u draw_wish.py plan --arm LF|G --seed 1 [--slow]
  python -I -B -u draw_wish.py pair --planner O|LF|G --hand C|LB|G --seed 1 [--slow]
  python -I -B -u draw_wish.py all [--jobs 13] [--slow]
  python -I -B -u draw_wish.py digest
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_state as cs  # noqa: E402
import circuit_state2c as c2c  # noqa: E402  (one beat of CS1's circuit class)
import circuit_plan as cp  # noqa: E402  (CS3: the wishes, the practice, the tests)
import hand_trace_toy as htt  # noqa: E402  (CH2: lanes, networks, controller; sets V10b's press distance, no screen)
import vision_draw as vd  # noqa: E402

OUT = HERE / "results" / "draw_wish"
S, VMAX = vd.S, vd.VMAX
PLANNER = "LF"                                             # by the pass marks' rule, from CS3's digest
SEEDS = (1, 2, 3)
KINDS = tuple(n for n, _ in cp.WISHES)
LEG_LO, LEG_HI = 12.0, 28.0
LEAD, LIFT_TICKS, TOL = 1.0, 10, 3.0
SLOW_P, SLOW_T = (0.5, 0.15, 0.05), 96                     # the declared revision's practice
PAIRS = ([("O", "C", 0)] + [("O", "LB", s) for s in SEEDS] + [(PLANNER, "C", s) for s in SEEDS]
         + [(PLANNER, "LB", s) for s in SEEDS] + [("G", "G", s) for s in SEEDS])


# ------------------------------------------------------------------------------------ the world
class WishWorld(vd.DrawWorld):
    """V10's canvas and timings with a wish in place of a guide. self.guide is the wished path: it is hidden from
    every lane that says which way to go and is used to score. A stroke ends when the pen has stayed up LIFT_TICKS."""

    def power_on(self):
        super().power_on()
        self.wish, self.a0, self.leg, self.up = -1, 0.0, 0.0, 0

    def _new_guide(self):
        r = self.rng
        self.wish = int(r.integers(0, cp.NW))
        self.a0 = float(r.uniform(0.0, 2.0 * math.pi))
        self.leg = float(r.uniform(LEG_LO, LEG_HI))
        self.kind = KINDS[self.wish]
        pts = [np.zeros(2)]
        for h in cp.WISHES[self.wish][1]:
            pts.append(pts[-1] + self.leg * vd._rot(self.a0 + h * math.pi / 2.0))
        pts = np.array(pts)
        lo, hi = pts.min(0), pts.max(0)
        off = 8.0 + r.uniform(0, 1, 2) * np.maximum((S - 17.0) - (hi - lo), 0.0) - lo      # vision_draw.place's rule
        self.guide = vd.Path_(pts + off)
        self.phase, self.react, self.since, self.s_prog, self.up = "approach", int(r.integers(10, 16)), 0, 0.0, 0

    def _clear(self, event):
        super()._clear(event)
        self.wish = -1

    def step(self, move, v, pen):
        r = self.rng
        self.ticks += 1
        self.event = None
        if move:
            n = float(np.linalg.norm(v))
            self.pos = self.pos + (v * (VMAX / n) if n > VMAX else v)
        self.pos = np.clip(self.pos, 1.0, S - 2.0)
        self.pen = bool(pen)
        if self.phase == "idle":
            self.timer -= 1
            if self.timer <= 0:
                self._new_guide()
                self.event = "guide"
            return
        if self.phase == "done":
            self.timer -= 1
            if self.timer <= 0:
                self._clear("gone")
            return
        self.since += 1
        if self.phase == "approach":
            if self.pen and float(np.linalg.norm(self.pos - self.guide.start)) <= 2.0:
                self.phase, self.up, self.event = "trace", 0, "pressed_start"
        elif self.pen:
            self.up = 0
        else:
            self.up += 1
            if self.up >= LIFT_TICKS:
                self.phase, self.timer, self.event = "done", int(r.integers(25, 51)), "lifted_end"
        if self.phase in ("approach", "trace") and self.since > vd.TIMEOUT:
            self._clear("missed")


def wish_on(w):
    return w.wish if w.phase in ("approach", "trace") else -1


# ------------------------------------------------------------------------------------ the glue
class Glue:
    """What sits between the planner and the hand. It measures and remembers a place; it never counts legs."""

    def __init__(self, B, seed):
        self.odo, self.fire, self.last_down = np.zeros(B), np.zeros(B, dtype=bool), np.zeros((B, 2))
        self.rz, self.rf = np.random.default_rng([seed, 97]), np.random.default_rng([seed, 96])

    def planner_lanes(self, worlds):
        """(lanes (B, 11) for this tick, the wish of each stream or -1, whether "leg done" is on)."""
        B = len(worlds)
        wish = np.array([wish_on(w) for w in worlds])
        done = self.fire.copy()
        self.fire[:] = False
        ev = np.where(done, cp.EV_DONE, cp.EV_DONE + 1 + self.rf.integers(0, 2, B))
        X = np.zeros((B, cp.NC), dtype=np.float32)
        X[np.arange(B), ev] = 1.0
        on = wish >= 0
        X[np.arange(B)[on], wish[on]] = 1.0
        return X, wish, done

    def hand_lanes(self, worlds, ans):
        """CH2's 17 lanes. The planner's answer stands where CH2's front end read the stroke's direction."""
        B = len(worlds)
        X = np.zeros((B, htt.N_LANES), dtype=np.float32)
        z = self.rz.normal(0.0, 1.0, (B, 3))
        for b, w in enumerate(worlds):
            x = X[b]
            hx, hy = w.pos[0] / S, w.pos[1] / S
            x[0], x[1], x[2], x[3], x[9] = hx, hy, 1.0 - hx, 1.0 - hy, float(w.pen)
            if wish_on(w) < 0:
                continue
            a = int(ans[b])
            heading = 1 <= a <= 4
            if w.phase == "approach" or (heading and not w.pen):        # a press point is shown
                p0 = w.guide.start if w.phase == "approach" else self.last_down[b]
                d = (p0 - w.pos + htt.PRESS_SD * z[b, :2]) / S
                x[4] = 1.0
                x[5], x[6], x[7], x[8] = htt._split(d)
            elif w.pen and heading:                                      # this way now
                x[10] = 1.0
                x[11], x[12], x[13], x[14] = htt._split(vd._rot(w.a0 + (a - 1) * math.pi / 2.0))
            elif w.pen and a == cp.DONE:                                 # the end is shown, nothing is left
                x[10], x[15] = 1.0, 1.0
                x[16] = min(max(htt.LEFT_SD * z[b, 2] / htt.END_PX, 0.0), 1.0)
        return np.clip(X, 0.0, 1.0)

    def after(self, b, w, before):
        """The odometer and the place where the pen was last down, after the world's step."""
        if w.event in ("guide", "pressed_start"):
            self.odo[b], self.fire[b] = 0.0, False
        if w.phase == "trace" and w.pen:
            if w.event != "pressed_start":
                self.odo[b] += float(np.linalg.norm(w.pos - before))
            self.last_down[b] = w.pos
            if self.odo[b] >= w.leg - LEAD:
                self.fire[b] = True
                self.odo[b] -= w.leg


# ------------------------------------------------------------------------------------ planners and hands
class Oracle:
    """CS3's answer rule (circuit_plan.plan_streams) as a counter. flip: every turn mirrored. short: one leg fewer.
    Both are for the selftest only."""

    def __init__(self, B, flip=False, short=False):
        self.k, self.flip, self.short = np.zeros(B, dtype=np.int64), flip, short

    def step(self, wish, done):
        on = wish >= 0
        self.k[~on] = 0
        w = np.maximum(wish, 0)
        legs = np.maximum(cp.LEGS[w] - 1, 1) if self.short else cp.LEGS[w]
        self.k[on & done & (self.k < legs)] += 1
        head = cp.HEAD[w, np.minimum(self.k, 3)]
        if self.flip:
            head = (4 - head) % 4
        return np.where(~on, cp.IDLE, np.where(self.k >= legs, cp.DONE, 1 + head))


class NetPlanner:
    """A practised CS3 network, one beat a tick, keeping its own state."""

    def __init__(self, net, arm, B):
        self.net, self.arm, self.h = net, arm, None
        if arm != "G":
            self.v_in, self.vs, self.vo = c2c._rest(net, B)
            self.reg = self.vs[-1]

    def step(self, X):
        x = torch.from_numpy(X)
        with torch.no_grad():
            if self.arm == "G":
                y, self.h = self.net.gru(x[:, None], self.h)
                return self.net.head(y[:, 0]).argmax(-1).numpy()
            self.v_in, self.vs, self.vo = c2c.one_beat(self.net, x, self.v_in, self.vs, self.vo, self.reg)
            self.reg = self.vs[-1]
            return self.vo.argmax(-1).numpy()


def plan_path(arm, seed, slow=False):
    return vd.WORK / f"plan_{arm}_s{seed}{'_slow' if slow else ''}.pt"


def slow_streams(B, T, rng, make=None):
    """Slow-event practice streams: each stream has its own leg-done chance, drawn from SLOW_P."""
    make = make or cp.plan_streams
    parts = [make(1, T, rng, float(rng.choice(SLOW_P))) for _ in range(B)]
    return tuple(np.concatenate([p[i] for p in parts], 0) for i in range(3))


def practise(arm, seed, slow=False, updates=cp.UPDATES):
    """CS3's practice (circuit_plan.train), unchanged. With slow: slow events and streams of 96 beats; CS3's own
    stream maker is kept aside and called for one stream at a time."""
    if not slow:
        return cp.train(arm, seed, updates)
    make, beats = cp.plan_streams, cp.T_TRAIN
    cp.plan_streams = lambda B, T, rng, p: slow_streams(B, T, rng, make)  # noqa: E731
    cp.T_TRAIN = SLOW_T
    try:
        return cp.train(arm, seed, updates)
    finally:
        cp.plan_streams, cp.T_TRAIN = make, beats


def load_planner(arm, seed, slow=False):
    net = cp.make(arm, seed)
    net.load_state_dict(torch.load(plan_path(arm, seed, slow), map_location="cpu")["model"])
    return net.eval()


def load_hand(arm, seed):
    net = htt.make(arm, seed)
    net.load_state_dict(torch.load(htt.ckpt(arm, seed), map_location="cpu")["model"])
    return net.eval()


# ------------------------------------------------------------------------------------ the test
def score(c):
    """V10's own measures (vision_draw.stroke_metrics) and, at 3 pixels, whether the wish was drawn right."""
    m = vd.stroke_metrics(c)
    g = c["guide"]
    if c["segs"]:
        q = np.concatenate([vd.seg_samples(a, b) for a, b in c["segs"]], 0)
        cov3 = float((vd._min_dist(g.dense, q) <= TOL).mean())
        stray3 = float((vd._min_dist(q, g.dense) > TOL).mean())
    else:
        cov3, stray3 = 0.0, 1.0
    m.update(cov3=cov3, stray3=stray3, lifted=bool(c["lifted_end"]),
             right=bool(m["started"] and c["lifted_end"] and cov3 >= 0.90 and stray3 <= 0.10))
    return m


def bench(planner="O", hand="C", p_net=None, h_net=None, B=200, T=1500, seed=7, flip=False, short=False):
    """CH2's bench with wishes. Returns the summary of every wish that came and ended within the test."""
    worlds = [WishWorld(np.random.default_rng([seed, 98, b])) for b in range(B)]
    glue, oracle = Glue(B, seed), Oracle(B)
    plan = Oracle(B, flip, short) if planner == "O" else NetPlanner(p_net, planner, B)
    if hand == "C":
        pol = htt.hand_policy(B)
    else:
        h, P = h_net.start(B), h_net.prepare()
    strokes, cur = [], [None] * B
    agree, wish_ticks, idle_ticks, idle_pen = 0, 0, 0, 0
    for t in range(T):
        Xp, wish, done = glue.planner_lanes(worlds)
        truth = oracle.step(wish, done)
        ans = plan.step(wish, done) if planner == "O" else plan.step(Xp)
        on = wish >= 0
        agree += int((ans[on] == truth[on]).sum())
        wish_ticks += int(on.sum())
        X = glue.hand_lanes(worlds, ans)
        if hand == "C":
            mv, v, pen = pol(X)
        else:
            with torch.no_grad():
                lmp, vv, h = h_net.tick(torch.from_numpy(X), h, P)
            mv, pen, v = (lmp[:, 0] > 0).numpy(), (lmp[:, 1] > 0).numpy(), vv.double().numpy()
        for b, w in enumerate(worlds):
            if w.phase == "idle":
                idle_ticks += 1
                idle_pen += bool(pen[b])
            before = w.pos.copy()
            w.step(bool(mv[b]), v[b], bool(pen[b]))
            glue.after(b, w, before)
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
                cur[b] = dict(guide=w.guide, kind=w.kind, t0=t + 1, segs=[], trace=[], first_press=None,
                              lifted_end=False, ms=None)
            elif w.event in ("gone", "missed"):
                if cur[b] is not None:
                    strokes.append(score(cur[b]))
                cur[b] = None
    for b in range(B):
        if cur[b] is not None and cur[b]["lifted_end"]:
            strokes.append(score(cur[b]))
    return summarize(strokes, agree, wish_ticks, idle_pen, idle_ticks)


def summarize(strokes, agree, wish_ticks, idle_pen, idle_ticks):
    med = lambda xs: round(float(np.median(xs)), 4) if xs else None  # noqa: E731
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    n = len(strokes)
    res = dict(wishes=n, right_pct=pct(sum(s["right"] for s in strokes), n),
               started_pct=pct(sum(s["started"] for s in strokes), n),
               lifted_pct=pct(sum(s["lifted"] for s in strokes), n),
               cover3_median=med([s["cov3"] for s in strokes]), stray3_median=med([s["stray3"] for s in strokes]),
               v10_coverage_median=med([s["coverage"] for s in strokes]),
               v10_accuracy_median_px=med([s["accuracy"] for s in strokes if s["accuracy"] is not None]),
               v10_start_and_finish_pct=pct(sum(s["started"] and s["finished"] for s in strokes), n),
               ms_median=med([s["ms"] for s in strokes if s["ms"] is not None]),
               planner_agrees_pct=pct(agree, wish_ticks), idle_pen_down_pct=pct(idle_pen, idle_ticks))
    res["by_wish"] = {k: dict(n=sum(s["kind"] == k for s in strokes),
                              right_pct=pct(sum(s["right"] for s in strokes if s["kind"] == k),
                                            sum(s["kind"] == k for s in strokes)),
                              cover3=med([s["cov3"] for s in strokes if s["kind"] == k])) for k in KINDS}
    return res


# ------------------------------------------------------------------------------------ runs
def tag(slow):
    return "_slow" if slow else ""


def run_plan(arm, seed, slow):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    vd.WORK.mkdir(parents=True, exist_ok=True)
    net, log, seconds = practise(arm, seed, slow)
    res = dict(arm=arm, seed=seed, slow=slow, trainable=net.trainable(), normal=cp.bench(net, "NORMAL"),
               slow_test=cp.bench(net, "SLOW"), log=log, seconds=seconds)
    torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, slow=slow), plan_path(arm, seed, slow))
    (OUT / f"plan_{arm}_s{seed}{tag(slow)}.json").write_text(json.dumps(res, indent=1))
    print(f"[plan {arm} s{seed}{tag(slow)}] normal {res['normal']} slow {res['slow_test']}", flush=True)


def run_pair(planner, hand, seed, slow):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    p_net = None if planner == "O" else load_planner(planner, seed, slow)
    h_net = None if hand == "C" else load_hand(hand, seed)
    res = bench(planner, hand, p_net, h_net)
    res.update(planner=planner, hand=hand, seed=seed, slow=slow, seconds=round(time.perf_counter() - t0, 1))
    (OUT / f"pair_{planner}_{hand}_s{seed}{tag(slow)}.json").write_text(json.dumps(res, indent=1))
    print(f"[pair {planner}+{hand} s{seed}{tag(slow)}] {res['wishes']} wishes, drawn right {res['right_pct']}%, started "
          f"{res['started_pct']}%, lifted {res['lifted_pct']}%, planner agrees {res['planner_agrees_pct']}%, by wish "
          f"{ {k: v['right_pct'] for k, v in res['by_wish'].items()} }", flush=True)


def _spawn(jobs, cmds, label):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    print(f"{time.strftime('%H:%M:%S')} {len(cmds)} {label} to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    todo, live, bad = list(cmds), [], 0
    while todo or live:
        while todo and len(live) < jobs:
            name, args = todo.pop(0)
            log = open(OUT / "logs" / f"{name}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "draw_wish.py")] + args
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, name))
        time.sleep(3)
        for item in list(live):
            p, log, name = item
            if p.poll() is not None:
                log.close()
                live.remove(item)
                bad += p.returncode != 0
                print(f"{time.strftime('%H:%M:%S')} ended rc={p.returncode} {name}; {len(todo)} waiting, {len(live)} "
                      "running", flush=True)
    print(f"{time.strftime('%H:%M:%S')} {label} ended; {bad} with a non-zero return code", flush=True)


def run_all(jobs, slow):
    extra = ["--slow"] if slow else []
    arms = (PLANNER,) if slow else (PLANNER, "G")
    plans = [(f"plan_{a}_s{s}{tag(slow)}", ["plan", "--arm", a, "--seed", str(s)] + extra) for a in arms for s in SEEDS
             if not (OUT / f"plan_{a}_s{s}{tag(slow)}.json").exists()]
    _spawn(jobs, plans, "planners")
    pairs = [p for p in PAIRS if p[0] == PLANNER] if slow else PAIRS
    cmds = [(f"pair_{p}_{h}_s{s}{tag(slow)}", ["pair", "--planner", p, "--hand", h, "--seed", str(s)] + extra)
            for p, h, s in pairs if not (OUT / f"pair_{p}_{h}_s{s}{tag(slow)}.json").exists()]
    _spawn(jobs, cmds, "pairs")


def digest():
    lines = ["CJ1 (draw_wish.py; pass_marks_cj1_draw_wish.txt): do a planner and the tracing hand draw a wished shape "
             "with nothing to follow?",
             "Test: 200 streams of 1,500 ticks, bench seed 7, the same wishes for every pair. 'right': wishes drawn right "
             "(pressed within 2 px of the start, ended by a lift,",
             "at least 90% of the wished path within 3 px of ink, at most 10% of the ink beyond 3 px of the path). "
             "'agrees': ticks with a wish on where the planner's answer is the oracle's.",
             "'v10 cov', 'v10 px': V10's coverage at 1.5 px and distance from the path (medians). Planners: O oracle, "
             f"{PLANNER} CS3's circuit, G CS3's GRU. Hands: C controller, LB circuit, G GRU.",
             ""]
    lines.append("PLANNERS as practised here, against CS3's result files (NORMAL: beats 129-256, all beats, whole shapes; "
                 "SLOW: all beats, whole shapes)")
    r_ok = []
    for slow in (False, True):
        for a in (PLANNER, "G"):
            for s in SEEDS:
                p = OUT / f"plan_{a}_s{s}{tag(slow)}.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                n, sl = r["normal"], r["slow_test"]
                same = "-"
                q = cp.OUT / f"{a}_s{s}.json"
                if not slow and q.exists():
                    same = "equal" if json.loads(q.read_text())["normal"] == n else "DIFFERENT"
                    r_ok.append(same == "equal")
                lines.append(f"  {a:2s} s{s}{' slow-event practice' if slow else '':20s} NORMAL {n[cp.FAR]:6.2f} {n['all']:6.2f} "
                             f"{n['whole_shapes_pct']:6.2f}   SLOW {sl['all']:6.2f} {sl['whole_shapes_pct']:6.2f}   "
                             f"CS3's NORMAL scores: {same}")
    lines += ["", "planner hand seed practice  wishes  right started lifted agrees  cover3 v10 cov  v10 px  ms    "
                  + "  ".join(f"{k[:9]:>9s}" for k in KINDS)]
    res = {}
    for slow in (False, True):
        for p, h, s in PAIRS:
            f = OUT / f"pair_{p}_{h}_s{s}{tag(slow)}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            res[(p, h, s, slow)] = r
            num = lambda v, w, d: f"{v:{w}.{d}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
            lines.append(f"{p:7s} {h:4s} {s:4d} {'slow' if slow else 'CS3':8s} {r['wishes']:7d} {num(r['right_pct'], 6, 2)} "
                         f"{num(r['started_pct'], 7, 2)} {num(r['lifted_pct'], 6, 2)} {num(r['planner_agrees_pct'], 6, 2)} "
                         f"{num(r['cover3_median'], 7, 3)} {num(r['v10_coverage_median'], 7, 3)} "
                         f"{num(r['v10_accuracy_median_px'], 7, 2)} {num(r['ms_median'], 5, 0)}  "
                         + "  ".join(num(r["by_wish"][k]["right_pct"], 9, 2) for k in KINDS))
    lines += ["", "MARKS"]
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    lines.append(f"  R  planners repeat CS3's NORMAL scores: {word(None if len(r_ok) < 6 else all(r_ok))} ({sum(r_ok)} of "
                 f"{len(r_ok)} equal)")
    v = res.get(("O", "C", 0, False))
    lines.append("  V  oracle + controller: " + ("not in" if v is None else
                 f"right {v['right_pct']}, least of the eight {min(x['right_pct'] for x in v['by_wish'].values())}: "
                 + word(v["right_pct"] >= 90.0 and all(x["right_pct"] >= 80.0 for x in v["by_wish"].values()))))
    for slow in (False, True):
        for m, p, h in (("H", "O", "LB"), ("P", PLANNER, "C"), ("J", PLANNER, "LB")):
            rs = [res.get((p, h, s, slow)) for s in SEEDS]
            if all(r is None for r in rs) or (slow and m == "H"):
                continue
            ok = None
            if all(r is not None for r in rs):
                ok = all(r["right_pct"] >= 80.0 for r in rs)
                if m == "J":
                    ok = ok and all(x["right_pct"] is not None and x["right_pct"] >= 60.0
                                    for r in rs for x in r["by_wish"].values())
            lines.append(f"  {m}{' with slow-event practice (CJ1b)' if slow else ''}  {p} + {h}, right "
                         f"{[r['right_pct'] if r else None for r in rs]}"
                         + (f", least of the eight {[min(x['right_pct'] for x in r['by_wish'].values()) if r else None for r in rs]}"
                            if m == "J" else "")
                         + (f", agrees {[r['planner_agrees_pct'] if r else None for r in rs]}" if m == "P" else "")
                         + f": {word(ok)}")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    rng = np.random.default_rng(5)
    X, y, _ = cp.plan_streams(64, 96, rng, 0.3)
    orc, same = Oracle(64), True
    for t in range(96):
        wish = np.where(X[:, t, :cp.NW].any(-1), X[:, t, :cp.NW].argmax(-1), -1)
        same &= bool((orc.step(wish, X[:, t, cp.EV_DONE] > 0.5) == y[:, t]).all())
    say("1. the oracle planner gives CS3's answers on CS3's streams", same)
    for arm in (PLANNER, "G"):
        net = cp.make(arm, 1).eval()
        with torch.no_grad():
            whole = net(torch.from_numpy(X[:16, :40])).argmax(-1).numpy()
        npl = NetPlanner(net, arm, 16)
        step = np.stack([npl.step(X[:16, t]) for t in range(40)], 1)
        say(f"2. {arm}: one beat at a time gives the answers of its whole forward pass", (whole == step).all())
    worlds = [WishWorld(np.random.default_rng([11, 98, b])) for b in range(200)]
    kinds, fits, lens = set(), True, True
    for w in worlds:
        w._new_guide()
        kinds.add(w.kind)
        fits &= bool((w.guide.pts >= 7.9).all() and (w.guide.pts <= S - 8.9).all())
        lens &= abs(w.guide.L - w.leg * len(cp.WISHES[w.wish][1])) < 1e-6
    say("3. wished paths: all eight kinds come, each fits the canvas, its length is legs times the leg length",
        len(kinds) == cp.NW and fits and lens)
    t0 = time.perf_counter()
    v = bench("O", "C", B=60, seed=11)
    dt = time.perf_counter() - t0
    say("4. oracle planner + hand-written controller on other streams (seed 11): at least 90% drawn right",
        v["right_pct"] >= 90.0, f"{v['wishes']} wishes, right {v['right_pct']}%, started {v['started_pct']}%, lifted "
        f"{v['lifted_pct']}%, median cover at 3 px {v['cover3_median']}, V10's coverage {v['v10_coverage_median']} and "
        f"distance {v['v10_accuracy_median_px']} px; by wish { {k: x['right_pct'] for k, x in v['by_wish'].items()} }")
    say("5. the oracle's answers equal themselves (agreement 100%) and the pen stays up while nothing is wished",
        v["planner_agrees_pct"] == 100.0 and v["idle_pen_down_pct"] == 0.0)
    f = bench("O", "C", B=60, seed=11, flip=True)
    turns = [k for k, h in cp.WISHES if len(h) > 1 and k != "zigzag-none"]
    say("6. the scoring catches a wrong shape: with every turn mirrored no shape with a turn is drawn right, and "
        "lines still are", all(f["by_wish"][k]["right_pct"] <= 5.0 for k in turns)
        and f["by_wish"]["line"]["right_pct"] >= 90.0, f"{ {k: x['right_pct'] for k, x in f['by_wish'].items()} }")
    sh = bench("O", "C", B=60, seed=11, short=True)
    say("7. ... and a missing leg: with one leg fewer no shape with two or more legs is drawn right",
        all(sh["by_wish"][k]["right_pct"] <= 5.0 for k in turns), f"{ {k: x['right_pct'] for k, x in sh['by_wish'].items()} }")
    Xs, ys, _ = slow_streams(8, SLOW_T, np.random.default_rng(3))
    quick = practise("G", 1, slow=True, updates=2)
    say("8. slow-event practice: streams have the planner's lanes and 96 beats, two updates of it run, and CS3's own "
        "stream maker is put back afterwards", Xs.shape == (8, SLOW_T, cp.NC) and ys.shape == (8, SLOW_T)
        and len(quick[1]) == 1 and cp.T_TRAIN == 48 and cp.plan_streams.__name__ == "plan_streams")
    say("9. 13 pairs planned, none twice", len(PAIRS) == 13 and len(set(PAIRS)) == 13)
    have = [a for a in ("LB", "G") if htt.ckpt(a, 1).exists()]
    for a in have:
        r = bench("O", a, h_net=load_hand(a, 1), B=20, T=600, seed=11)
        print(f"  CH2's saved hand {a} seed 1 loads and runs: {r['wishes']} wishes on other streams, right {r['right_pct']}%",
              flush=True)
    if not have:
        print("  CH2's saved hands are not on this machine; the pairs with network hands run on the rented one", flush=True)
    print(f"  timing: {dt / (60 * 1500) * 1e6:.0f} microseconds a stream-tick for the oracle pair "
          f"({dt / 60 * 200 / 60:.1f} min for the bench)", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "plan", "pair", "all", "digest"])
    ap.add_argument("--arm", choices=(PLANNER, "G"))
    ap.add_argument("--planner", choices=("O", PLANNER, "G"))
    ap.add_argument("--hand", choices=("C", "LB", "G"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--slow", action="store_true")
    ap.add_argument("--jobs", type=int, default=13)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "plan":
        run_plan(a.arm, a.seed, a.slow)
    elif a.cmd == "pair":
        run_pair(a.planner, a.hand, a.seed, a.slow)
    elif a.cmd == "all":
        run_all(a.jobs, a.slow)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
