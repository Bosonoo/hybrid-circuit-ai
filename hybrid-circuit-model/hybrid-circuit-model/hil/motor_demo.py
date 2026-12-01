"""The drawing task for a motor head (HANDOFF build step 4b): demonstrations by the pen holder, and the same task
with the commands chosen by an outside policy instead.

    python hil\\motor_demo.py --demos 240 --out runs\\motor\\demos.npz      # pen-holder demonstrations, simulated

Everything except the choice of commands stays as in `run draw`: the circuit, the line-in measurement, and the
cursor that moves at U px/s per step of the lines away from their zero. Every TICK seconds the policy sees one
feature vector (tick_features) and chooses one action:
    0 wait   1-4 the commands 00, 01, 10, 11   5 rest (take the current levels as the new zero: lifting the mouse)
    6 done (pen up: the shape is finished)
The shape and size are not in the features: the policy must get them from the request.
In the demonstrations the pen holder of hil/draw.py drives, and each tick is labelled with what it did next.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "app")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hil.board import SizedPenHolder  # noqa: E402
from hil.draw import (CALIBRATE, DECIDE_EVERY, MEASURE_EVERY, MEMORIES, U, LineTracker, SimFeed,  # noqa: E402
                      step_size)

TICK = 0.08            # one policy step per 80 ms frame (the speech frame clock)
EXPERT_GAP = 0.32      # the teacher's minimum time between commands: 4 ticks (the pen holder uses 0.35 s)
ACTIONS = ["wait", "00", "01", "10", "11", "rest", "done"]
D_FEAT = 32
R_NORM, V_NORM = 200.0, 60.0


class DelayedSimFeed(SimFeed):
    """The simulated line-in, `delay` seconds late (the real line-in adds about 0.1 s)."""

    def __init__(self, trace, delay=0.0, **kw):
        super().__init__(trace, **kw)
        self.delay_n = int(round(delay * 1000))
        self.hold = deque()

    def update(self, tracker):
        new = self.trace[self.i:]
        self.i = len(self.trace)
        self.hold.extend(new)
        n = max(0, len(self.hold) - self.delay_n)
        part = [self.hold.popleft() for _ in range(n)]
        if part:
            saved, si = self.trace, self.i
            self.trace, self.i = part, 0
            super().update(tracker)
            self.trace, self.i = saved, si


def tick_features(pen, now, t_draw):
    """What the policy sees each tick (no shape, no target): 32 numbers."""
    p = pen.p / R_NORM
    v = pen.v / V_NORM
    lz = (pen.L - pen.zero) / 2.0
    lv = pen.L / 2.0
    since, way = [], []
    for axis in (0, 1):
        t_last, w = pen.axis_last[axis]
        since.append(min(now - t_last, 2.0) / 2.0)
        way.append(float(w))
    el = (now - t_draw) / 30.0
    four = []
    for x in p:
        for k in (1, 2):
            four += [math.sin(math.pi * k * x / 2), math.cos(math.pi * k * x / 2)]
    f = list(p) + list(v) + list(lz) + list(lv) + since + way + [el] + four
    return np.array(f + [0.0] * (D_FEAT - len(f)), dtype=np.float32)


class DemoPen(SizedPenHolder):
    """The pen holder, recording one feature vector per tick and what it did in the tick that followed."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.ticks = []            # (t, features)
        self.events = []           # (t, action)
        self.t_draw = None
        self.next_tick = None
        self.t_done = None

    def poll(self, now):
        zeros, phase = self.rezeros, self.phase
        cmds = super().poll(now)
        if self.phase == "draw" and self.t_draw is None:
            self.t_draw, self.next_tick = now, now
        if self.t_draw is not None and self.t_done is None:
            for c in cmds:
                self.events.append((now, ACTIONS.index(c)))
            if self.rezeros > zeros and phase == "draw":
                self.events.append((now, ACTIONS.index("rest")))
            if phase == "draw" and self.phase != "draw":
                self.t_done = now
                self.events.append((now, ACTIONS.index("done")))
            elif now >= self.next_tick and self.phase == "draw":
                self.ticks.append((now, tick_features(self, now, self.t_draw)))
                self.next_tick += TICK
        return cmds

    def labelled(self):
        """[(features, action)]: each tick's action is the first thing done in the TICK after it."""
        done = ACTIONS.index("done")
        out = []
        for t, f in self.ticks:
            acts = [a for te, a in self.events if t <= te < t + TICK]
            out.append((f, done if done in acts else (acts[0] if acts else 0)))
        if self.t_done is not None and out and out[-1][1] != done:
            out.append((self.ticks[-1][1], done))
        return out


class MotorPen(SizedPenHolder):
    """The same task with the commands chosen by `policy(features, request) -> action` every TICK.

    The pen holder's steering is switched off: no shape is consulted for commands. Its measuring, cursor and
    calibration stay (the environment). The shape object is kept only to draw the dashed target on the page.
    """

    def __init__(self, *a, policy=None, max_seconds=60.0, expert=False, beta=0.0, seed=0, **k):
        super().__init__(*a, **k)
        self.policy = policy
        self.max_seconds = max_seconds
        self.t_draw = self.next_tick = self.t_done = None
        self.actions = []
        self.record_expert, self.beta = expert, beta       # DAgger: the pen holder's choice from where we are
        self.rng = np.random.default_rng(seed)
        self.dagger = []                                    # (features, expert action) per tick
        self._want = (np.zeros(2), "move")
        self._teacher_ticks = deque()                       # real time: which pending ticks the teacher took

    def expert_label(self, now):
        """What the pen holder would do now, from the state the policy has led to (no side effects)."""
        out = self._want
        if out is None:
            return ACTIONS.index("done")
        vel, mode = out
        if mode == "stop":
            target = self.zero.copy()
            quiet = all(now - t > self.seen[axis][1] for t, axis, _ in self.pending)
            if quiet and np.all(np.abs(self.L - self.zero) < 0.75):
                return ACTIONS.index("rest")
        else:
            target = np.clip(self.zero + vel / U, -self.LIMIT, self.LIMIT)
        if now - self.last_cmd < EXPERT_GAP - 1e-6:
            return 0
        Lp = self._predicted(now)
        err = target - Lp
        options = []
        for axis in (0, 1):
            way = 1 if err[axis] > 0 else -1
            t_last, way_last = self.axis_last[axis]
            if way != way_last and now - t_last < self.seen[axis][1]:
                continue
            delta = way * step_size(axis, way, Lp[axis])
            better = abs(err[axis]) - abs(err[axis] - delta)
            if better > 0.2 and abs(Lp[axis] + delta) <= self.LIMIT + 0.3:
                options.append((better + (0.05 if axis != self.last_axis else 0.0), axis, way))
        if not options:
            return 0
        _, axis, way = max(options)
        return ACTIONS.index(f"{axis}{1 if way > 0 else 0}")

    def poll(self, now):
        if now - self.last_measure >= MEASURE_EVERY:
            dt = now - self.last_measure
            self.last_measure = now
            self.feed.update(self.tracker)
            m = self.tracker.measure()
            if m is not None:
                self.duty, self.rate = m
            if self.phase == "calibrate":
                if m is not None and CALIBRATE[0] <= now <= CALIBRATE[1]:
                    self.cal.append(m)
                if now > CALIBRATE[1] and self.cal:
                    c = np.array(self.cal)
                    self.rest = (float(c[:, 0].mean()), float(np.exp(np.log(c[:, 1]).mean())))
                    self._start_next(now)
                    self.t_draw, self.next_tick = now, now
                elif now > CALIBRATE[1] + 5.0:
                    self.problem = "the lines couldn't be measured"
                    self.phase, self.finished = "finished", True
            elif not self.finished:
                self.L = self._levels()
                self.v = U * (self.L - self.zero)
                self.p = self.p + self.v * dt
                self.records.append((now, float(self.p[0]), float(self.p[1]), self.phase == "draw", self.shape_index))
                self.pending = [x for x in self.pending if now - x[0] < self.seen[x[1]][1]]
                if self.phase == "draw" and self.shape is not None and self._want is not None:
                    self._want = self.shape.want(self.p, self.v, now)      # the shadow pen holder's progress
            self._publish(now)
        if self.phase != "draw" or self.finished:
            return []
        if hasattr(self.policy, "submit"):                 # real time: the policy answers a little later
            out = []
            if now >= self.next_tick:
                self.next_tick += TICK
                f = tick_features(self, now, self.t_draw)
                self.policy.submit(f)                      # every tick goes to the policy, in order
                teacher = False
                if self.record_expert:
                    e = self.expert_label(now)
                    self.dagger.append((f, e))
                    if self.beta > 0 and self.rng.random() < self.beta:
                        teacher = True
                        out = self._act(now, e)            # this tick the teacher acts; the policy's answer is dropped
                self._teacher_ticks.append(teacher)
                if self.finished:
                    return out
            a = self.policy.result()
            if a is not None:
                if self._teacher_ticks and self._teacher_ticks.popleft():
                    return out
                return out + self._act(now, int(a))
            if now - self.t_draw > self.max_seconds:
                return out + self._act(now, ACTIONS.index("done"))
            return out
        if now < self.next_tick:
            return []
        self.next_tick += TICK
        f = tick_features(self, now, self.t_draw)
        a = int(self.policy(f))
        if self.record_expert:
            e = self.expert_label(now)
            self.dagger.append((f, e))
            if self.beta > 0 and self.rng.random() < self.beta:
                a = e
        return self._act(now, a)

    def _act(self, now, a):
        if now - self.t_draw > self.max_seconds:
            a = ACTIONS.index("done")
        self.actions.append((round(now, 3), ACTIONS[a]))
        if ACTIONS[a] == "done":
            self._finish_shape(now)
            self.finished, self.phase = True, "finished"
            return []
        if ACTIONS[a] == "rest":
            self.zero = self.L.copy()
            self.v = np.zeros(2)
            self.rezeros += 1
            if getattr(self.shape, "phase", None) == "stop":   # the shadow square moves on to its next side
                self.shape.stopped(now)
            return []
        if a == 0:
            return []
        cmd = ACTIONS[a]
        axis, way = int(cmd[0]), (1 if cmd[1] == "1" else -1)
        if way * self.L[axis] > self.LIMIT:                # the pen holder's own limit: stay in the trained range
            self.actions[-1] = (self.actions[-1][0], "wait (limit)")
            return []
        Lp = self._predicted(now)
        self.pending.append((now, axis, way * step_size(axis, way, Lp[axis])))
        self.axis_last[axis] = (now, way)
        self.last_axis = axis
        self.last_cmd = now
        self.sent.append((round(now, 3), cmd))
        return [cmd]


def score(pen):
    return pen.results[0] if pen.results else dict(passed=False, error="nothing drawn")


def run_episode(shape="circle", size="medium", seed=0, delay=0.0, policy=None, link=None, feed=None, latency=None,
                realtime=False, limit=90.0, state=None, **motor_kw):
    """One shape, simulated unless link/feed are given. Returns the pen (DemoPen or MotorPen)."""
    import threading

    from hil.board_sim import SimBoard, SimLink
    from hil.play import play
    f = np.load(ROOT / "runs" / "w1_final.npz")
    p = {k: f[k].copy() for k in ("w", "a", "b", "c", "k")}
    trace = None
    if link is None:
        trace = []
        link = SimLink(SimBoard(load="resistor"))
        feed = DelayedSimFeed(trace, delay=delay, seed=seed)
    state = state or dict(lock=threading.Lock(), points=[], targets=[], scores=[], phase="", t=0.0, drawing=1)
    lat = delay if latency is None else latency
    cls = MotorPen if policy is not None else DemoPen
    kw = dict(policy=policy, seed=seed, **motor_kw) if policy is not None else {}
    pen = cls(feed, LineTracker(), [shape], state, latency=lat, size=size, **kw)
    pen.loop_stats = play(link, p, seconds=limit, auto=pen, keys=None, trace=trace, realtime=realtime,
                          out=lambda *a, **k: None, memories=MEMORIES, seed=seed)
    return pen


def _demo(args):
    """One demonstration by the teacher: the pen holder's rules acting on the same 80 ms ticks as the policy."""
    shape, size, seed, delay = args
    pen = run_episode(shape, size, seed, delay, policy=lambda f: 0, expert=True, beta=1.0)
    return dict(shape=shape, size=size, seed=seed, delay=delay, ticks=pen.dagger, result=score(pen))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", type=int, default=240)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--out", default="runs/motor/demos.npz")
    args = ap.parse_args()
    from multiprocessing import Pool
    rng = np.random.default_rng(args.first_seed)
    jobs = [(["circle", "square"][i % 2], ["small", "medium", "large"][(i // 2) % 3], args.first_seed + i,
             float(rng.choice([0.0, 0.05, 0.10, 0.15]))) for i in range(args.demos)]
    with Pool(12) as pool:
        eps = pool.map(_demo, jobs)
    feats, acts, ep_id, meta = [], [], [], []
    for k, e in enumerate(eps):
        for f, a in e["ticks"]:
            feats.append(f)
            acts.append(a)
            ep_id.append(k)
        meta.append(dict(shape=e["shape"], size=e["size"], seed=e["seed"], delay=e["delay"],
                         passed=bool(e["result"].get("passed")), n=len(e["ticks"])))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, feats=np.array(feats), acts=np.array(acts), episode=np.array(ep_id),
                        meta=np.array([str(m) for m in meta]))
    import json
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=1))
    counts = np.bincount(np.array(acts), minlength=len(ACTIONS))
    print(f"{len(eps)} demonstrations, {len(acts)} ticks; actions {dict(zip(ACTIONS, counts.tolist()))}; "
          f"pen holder passed {sum(m['passed'] for m in meta)}/{len(meta)}")


if __name__ == "__main__":
    main()
