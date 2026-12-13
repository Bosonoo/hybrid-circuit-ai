"""V10: first strokes. Tracing a guide with the pen down while the eye watches (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v10_first_strokes.txt (2:53 am).

vision_eye.py's 128 x 128 screen as a plain canvas, 20 ms ticks. After 1-4 s of nothing a guide appears: a dark grey
open path (pixels within 1 px of it, shade 0.25) with a black 3 x 3 dot at its start. While the pen is down it leaves
black ink (pixels within 1 px of its path). 25-50 ticks after the pen lifts at the end, guide and ink vanish; a guide
not finished within 8 s vanishes too. The teacher: Y8's pointing teacher to the start (pen up), press within 0.5 px,
follow the path at 2 px a tick looking 3 px ahead, lift within 1 px of the end; from any state, what to do from there.
The pet sees vision_eye.py's PF view (event periphery, sharp 32 x 32 eye on the pen, hand sense) and whether its pen
is down. A GRU (384) says every tick: move or stay, the velocity, pen down or up. Practice: vision_eye.py's DAgger
recipe (3,000 updates of 32 streams x 512 ticks; the network drives with chance rising to 0.8 by update 1,000).

usage (from lane_bench/):
  python -I -B -u vision_draw.py check
  python -I -B -u vision_draw.py all --seed 1 [--updates 3000]
  python -I -B -u vision_draw.py digest
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402  (the screen, the periphery's pixels, the eye)

OUT = HERE / "results" / "draw"
WORK = ve.WORK
S, P, FV = ve.S, ve.P, ve.FV
VMAX = ve.VMAX              # 6 px a tick at most
DRAW_V = 2.0                # tracing speed, px a tick
LOOK = 3.0                  # the teacher looks this far ahead along the path
GAIN, STOP = 0.25, 0.5      # Y8's pointing teacher
WIDTH = 1.0                 # guide and ink: pixels whose centres lie within this of the path
BG, CURSOR = ve.BG, ve.CURSOR
GUIDE, INK, DOT = 0.25, 0.05, 0.05
H = 384
N_IN = 2 * P * P + 2 + FV * FV + 1
SHAPES = ("line", "arc", "ring", "corner", "square", "triangle", "zigzag")
TIMEOUT = 400               # ticks (8 s)
STEP = 0.25                 # path sampling, px


# ------------------------------------------------------------------------------------ paths
def _rot(a):
    return np.array([math.cos(a), math.sin(a)])


def make_shape(rng, kind):
    """An open polyline (n, 2), not yet placed."""
    a = rng.uniform(0, 2 * math.pi)
    sgn = 1.0 if rng.random() < 0.5 else -1.0
    if kind == "line":
        pts = [np.zeros(2), rng.uniform(16, 48) * _rot(a)]
    elif kind in ("arc", "ring"):
        r = rng.uniform(8, 20)
        sweep = math.radians(rng.uniform(90, 300) if kind == "arc" else 330.0)
        n = max(8, int(sweep * r / 2.0))
        ang = a + sgn * np.linspace(0.0, sweep, n + 1)
        pts = list(np.stack([r * np.cos(ang), r * np.sin(ang)], 1))
    elif kind == "corner":
        l1, l2 = rng.uniform(12, 30, 2)
        interior = math.radians(rng.uniform(60, 150))
        p1 = l1 * _rot(a)
        pts = [np.zeros(2), p1, p1 + l2 * _rot(a + sgn * (math.pi - interior))]
    elif kind == "square":
        s = rng.uniform(12, 28)
        u, v = _rot(a), sgn * _rot(a + math.pi / 2)
        pts = [np.zeros(2), s * u, s * u + s * v, s * v, 0.25 * s * v]
    elif kind == "triangle":
        s = rng.uniform(14, 30)
        r = s / math.sqrt(3.0)
        vs = [r * _rot(a + sgn * k * 2 * math.pi / 3) for k in range(3)]
        pts = [vs[0], vs[1], vs[2], vs[2] + 0.85 * (vs[0] - vs[2])]
    else:                                                 # zigzag
        n = int(rng.integers(3, 6))
        p = np.zeros(2)
        pts = [p]
        for k in range(n):
            turn = math.radians(rng.uniform(40, 70)) * (1 if k % 2 == 0 else -1) * sgn
            p = p + rng.uniform(8, 16) * _rot(a + turn)
            pts.append(p)
    return np.array(pts, dtype=np.float64)


class Path_:
    """A placed open path: points, dense samples every STEP px with their arc length, the pixels it covers."""

    def __init__(self, pts):
        self.pts = pts
        seg = np.diff(pts, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(ln)])
        self.L = float(self.cum[-1])
        self.s = np.arange(0.0, self.L + 1e-9, STEP)
        if self.s[-1] < self.L:
            self.s = np.append(self.s, self.L)
        self.dense = self.at(self.s)
        self.start, self.end = pts[0].copy(), pts[-1].copy()
        self.mask = raster(self.dense)

    def at(self, s):
        s = np.clip(np.atleast_1d(np.asarray(s, dtype=np.float64)), 0.0, self.L)
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.pts) - 2)
        seg_len = np.maximum(self.cum[i + 1] - self.cum[i], 1e-12)
        f = ((s - self.cum[i]) / seg_len)[:, None]
        out = self.pts[i] + f * (self.pts[i + 1] - self.pts[i])
        return out

    def nearest(self, p, s_lo, s_hi):
        """(arc length, distance) of the path point nearest to p among those with arc length in [s_lo, s_hi]."""
        m = (self.s >= s_lo) & (self.s <= s_hi)
        if not m.any():
            m = np.ones_like(self.s, dtype=bool)
        d = np.linalg.norm(self.dense[m] - p, axis=1)
        k = int(np.argmin(d))
        return float(self.s[m][k]), float(d[k])


def place(rng, kind):
    pts = make_shape(rng, kind)
    lo, hi = pts.min(0), pts.max(0)
    span = hi - lo
    room = (S - 17.0) - span
    off = 8.0 + rng.uniform(0, 1, 2) * np.maximum(room, 0.0) - lo
    return Path_(pts + off)


def raster(samples, width=WIDTH):
    """Pixels (centres at whole numbers) within `width` of any of the sample points."""
    m = np.zeros((S, S), dtype=bool)
    if len(samples) == 0:
        return m
    base = np.round(samples).astype(np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            px = base + np.array([dx, dy])
            ok = (np.linalg.norm(px - samples, axis=1) <= width + 1e-9) & (px[:, 0] >= 0) & (px[:, 0] < S) & \
                 (px[:, 1] >= 0) & (px[:, 1] < S)
            m[px[ok, 1], px[ok, 0]] = True
    return m


def seg_samples(a, b):
    n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / STEP)))
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    return a + t * (b - a)


# ------------------------------------------------------------------------------------ the canvas
class DrawWorld:
    def __init__(self, rng):
        self.rng = rng
        self.power_on()

    def power_on(self):
        r = self.rng
        self.pos = r.uniform(2.0, S - 3.0, 2)
        self.pen = False
        self.ink = np.zeros((S, S), dtype=bool)
        self.guide, self.kind = None, None
        self.phase, self.timer, self.react = "idle", int(r.integers(50, 201)), 0
        self.since, self.s_prog = 0, 0.0
        self.ticks, self.event = 0, "power_on"

    def _new_guide(self):
        r = self.rng
        self.kind = SHAPES[int(r.integers(0, len(SHAPES)))]
        self.guide = place(r, self.kind)
        self.phase, self.react, self.since, self.s_prog = "approach", int(r.integers(10, 16)), 0, 0.0

    def _clear(self, event):
        self.guide, self.kind = None, None
        self.ink[:] = False
        self.phase, self.timer = "idle", int(self.rng.integers(50, 201))
        self.event = event

    def render(self):
        f = np.full((S, S), BG, dtype=np.float32)
        if self.guide is not None:
            f[self.guide.mask] = GUIDE
            sx, sy = (int(round(v)) for v in self.guide.start)
            f[max(sy - 1, 0):sy + 2, max(sx - 1, 0):sx + 2] = DOT
        f[self.ink] = INK
        cx, cy = int(round(self.pos[0])), int(round(self.pos[1]))
        f[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = CURSOR
        return f

    @staticmethod
    def _go(goal, pos):
        d = goal - pos
        if float(np.linalg.norm(d)) <= STOP:
            return 0, np.zeros(2), 1                      # there: press
        v = d * GAIN
        sp = float(np.linalg.norm(v))
        if sp > VMAX:
            v = v * (VMAX / sp)
        return 1, v, 0

    def teacher(self):
        """(move, velocity, pen) the teacher wants at the current state."""
        if self.guide is None or self.react > 0 or self.phase in ("idle", "done"):
            return 0, np.zeros(2), 0
        g = self.guide
        if self.phase == "approach":
            return self._go(g.start, self.pos)
        if not self.pen:                                  # lifted early: back to where it left the path, press again
            return self._go(g.at(self.s_prog)[0], self.pos)
        if self.s_prog >= g.L - 1.0 and float(np.linalg.norm(g.end - self.pos)) <= 1.0:
            return 0, np.zeros(2), 0                      # the end: lift
        aim = g.at(min(self.s_prog + LOOK, g.L))[0]
        d = aim - self.pos
        dist = float(np.linalg.norm(d))
        if dist < 1e-9:
            return 0, np.zeros(2), 1
        v = d if (self.s_prog + LOOK >= g.L and dist <= DRAW_V) else d * (DRAW_V / dist)
        return 1, v, 1

    def step(self, move=None, v=None, pen=None, practice=True):
        r = self.rng
        self.ticks += 1
        self.event = None
        before = self.pos.copy()
        if practice:
            move, v, pen = self.teacher()
            if move:
                self.pos = self.pos + v + r.normal(0.0, 0.2, 2)
            if self.guide is not None and r.random() < 0.03:
                self.pos = self.pos + r.normal(0.0, 2.0, 2)
        elif move:
            n = float(np.linalg.norm(v))
            self.pos = self.pos + (v * (VMAX / n) if n > VMAX else v)
        self.pos = np.clip(self.pos, 1.0, S - 2.0)
        was_down = self.pen
        self.pen = bool(pen)
        if self.pen:
            self.ink |= raster(seg_samples(before, self.pos))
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
        g = self.guide
        self.since += 1
        if self.react > 0:
            self.react -= 1
        if self.phase == "approach":
            if self.pen and float(np.linalg.norm(self.pos - g.start)) <= 2.0:
                self.phase = "trace"
                self.s_prog = g.nearest(self.pos, 0.0, 6.0)[0]
                self.event = "pressed_start"
        elif self.phase == "trace":
            if self.pen:
                self.s_prog = max(self.s_prog, g.nearest(self.pos, self.s_prog - 2.0, self.s_prog + 6.0)[0])
            elif was_down and self.s_prog >= g.L - 3.0 and float(np.linalg.norm(self.pos - g.end)) <= 3.0:
                self.phase, self.timer = "done", int(r.integers(25, 51))
                self.event = "lifted_end"
        if self.phase in ("approach", "trace") and self.since > TIMEOUT:
            self._clear("missed")


# ------------------------------------------------------------------------------------ the pet's view and network
def inputs(frames, on, off, worlds):
    B = len(worlds)
    hand = np.array([w.pos for w in worlds], dtype=np.float32) / (S / 2.0) - 1.0
    eye = ve.fovea(frames, [w.pos for w in worlds])
    pen = np.array([[1.0 if w.pen else 0.0] for w in worlds], dtype=np.float32)
    return np.concatenate([on.reshape(B, -1), off.reshape(B, -1), hand, eye, pen], 1).astype(np.float32)


class DrawNet(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.gru = nn.GRU(N_IN, H, batch_first=True)
        self.head = nn.Linear(H, 4)                       # move (logit), velocity x y, pen (logit)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        z = self.head(o)
        return z[..., 0], VMAX * torch.tanh(z[..., 1:3]), z[..., 3], h


def trainable(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


class Practice:
    def __init__(self, B, seed):
        self.rng = np.random.default_rng([seed, 31])
        self.worlds = [DrawWorld(np.random.default_rng([seed, 32, b])) for b in range(B)]
        self.retina = ve.PRetina(B)
        for b, w in enumerate(self.worlds):
            self.retina.reset(b, w.render())

    def window(self, T, reset_p, net=None, h=None, p_net=0.0):
        B = len(self.worlds)
        reset = self.rng.random(B) < reset_p
        drive = (self.rng.random(B) < p_net) if net is not None else np.zeros(B, dtype=bool)
        if drive.any():
            hg = h * torch.from_numpy(~reset).to(h.device).float()[None, :, None]
        for b in np.nonzero(reset)[0]:
            self.worlds[b].power_on()
            self.retina.reset(b, self.worlds[b].render())
        X = np.zeros((B, T, N_IN), dtype=np.float32)
        mv = np.zeros((B, T), dtype=np.float32)
        vel = np.zeros((B, T, 2), dtype=np.float32)
        pn = np.zeros((B, T), dtype=np.float32)
        nm = nv = npn = None
        for t in range(T):
            frames = np.stack([w.render() for w in self.worlds])
            on, off = self.retina(frames)
            X[:, t] = inputs(frames, on, off, self.worlds)
            if drive.any():
                with torch.no_grad():
                    lm, vv, lp, hg = net(torch.from_numpy(X[:, t]).to(hg.device)[:, None], hg)
                nm, nv = (lm[:, 0] > 0).cpu().numpy(), vv[:, 0].double().cpu().numpy()
                npn = (lp[:, 0] > 0).cpu().numpy()
            for b, w in enumerate(self.worlds):
                m, v, p = w.teacher()
                mv[b, t], vel[b, t], pn[b, t] = m, v, p
                if drive[b]:
                    w.step(bool(nm[b]), nv[b], bool(npn[b]), practice=False)
                else:
                    w.step(practice=True)
        return X, mv, vel, pn, reset


def ckpt_path(seed):
    return WORK / f"draw_s{seed}.pt"


def loss_of(net, X, mv, vel, pn, h):
    lm, lv, lp, hn = net(X, h)
    l_move = F.binary_cross_entropy_with_logits(lm, mv)
    l_vel = (((lv - vel) / VMAX) ** 2).sum(-1).mul(mv).sum() / mv.sum().clamp(min=1.0)
    l_pen = F.binary_cross_entropy_with_logits(lp, pn)
    return l_move + 4.0 * l_vel + l_pen, l_move, l_vel, l_pen, lm, lp, hn


def train(seed, dev, updates=3000, B=32, T=512, lr0=1e-3, reset_p=0.05):
    torch.manual_seed(seed)
    net = DrawNet(seed).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = Practice(B, seed)
    h = torch.zeros(1, B, H, device=dev)
    print(f"draw s{seed}: {trainable(net):,} trainable, {N_IN:,} lanes in; {updates} updates of {B} streams x {T} "
          f"ticks, DAgger", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000)
        X, mv, vel, pn, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        X, mv, vel, pn = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, pn))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_pen, lm, lp, hn = loss_of(net, X, mv, vel, pn, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_vel), float(l_pen), float(((lm > 0).float() == mv).float().mean()),
                           float(((lp > 0).float() == pn).float().mean())])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            pen_loss=round(float(a[2]), 4), move_right_pct=round(100 * float(a[3]), 2),
                            pen_right_pct=round(100 * float(a[4]), 2)))
            print(f"{time.strftime('%H:%M:%S')} draw s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[3]:.2f}% right)  velocity {a[1]:.4f}  pen {a[2]:.4f} ({100 * a[4]:.2f}% right)  "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
    secs = round(time.perf_counter() - t0, 1)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), seed=seed, log=log), ckpt_path(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"draw_s{seed}.json").write_text(json.dumps(dict(
        seed=seed, trainable=trainable(net), lanes_in=N_IN, updates=updates, streams=B, ticks=T, lr=lr0,
        reset=reset_p, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


# ------------------------------------------------------------------------------------ the bench
def _min_dist(a, b):
    """For each point of a (n, 2), the distance to the nearest point of b (m, 2); chunked."""
    out = np.empty(len(a))
    for i in range(0, len(a), 512):
        d = np.linalg.norm(a[i:i + 512, None, :] - b[None, :, :], axis=2)
        out[i:i + 512] = d.min(1)
    return out


def stroke_metrics(st):
    g = st["guide"]
    segs = st["segs"]
    if segs:
        q = np.concatenate([seg_samples(a, b) for a, b in segs], 0)
        cov_d = _min_dist(g.dense, q)
        acc_d = _min_dist(q, g.dense)
        coverage = float((cov_d <= 1.5).mean())
        accuracy = float(acc_d.mean())
        stray = float((acc_d > 3.0).mean())
    else:
        coverage, accuracy, stray = 0.0, None, None
    started = st["first_press"] is not None and float(np.linalg.norm(st["first_press"] - g.start)) <= 2.0
    finished = st["lifted_end"] and coverage >= 0.8
    jerk = None
    tr = np.array(st["trace"]) if len(st["trace"]) >= 6 else None
    if tr is not None:
        dt = 0.02
        v = np.diff(tr, axis=0) / dt
        a = np.diff(v, axis=0) / dt
        j = np.diff(a, axis=0) / dt
        dur = (len(tr) - 1) * dt
        length = float(np.linalg.norm(np.diff(tr, axis=0), axis=1).sum())
        if length > 1.0:
            jerk = float((j ** 2).sum(1).sum() * dt * dur ** 5 / length ** 2)
    return dict(kind=st["kind"], L=round(g.L, 1), coverage=coverage, accuracy=accuracy, stray=stray, started=started,
                finished=finished, ms=st["ms"], jerk=jerk)


def run_bench(policy, B=200, T=1500, seed=7):
    """Closed loop from blank. policy(frames, on, off, worlds) -> (move (B,) bool, v (B, 2), pen (B,) bool)."""
    worlds = [DrawWorld(np.random.default_rng([seed, 98, b])) for b in range(B)]
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    strokes, cur = [], [None] * B
    quiet = [dict(pen=False, move=False) for _ in range(B)]
    stretches = []
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        on, off = retina(frames)
        mv, v, pen = policy(frames, on, off, worlds)
        for b, w in enumerate(worlds):
            q = quiet[b]
            if q is not None:
                q["pen"] = q["pen"] or bool(pen[b])
                q["move"] = q["move"] or bool(mv[b])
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
                    strokes.append(stroke_metrics(cur[b]))
                cur[b] = None
                quiet[b] = dict(pen=False, move=False)
    for b in range(B):
        if cur[b] is not None and cur[b]["lifted_end"]:
            strokes.append(stroke_metrics(cur[b]))
        if quiet[b] is not None:
            stretches.append(quiet[b])
    return summarize(strokes, stretches)


def summarize(strokes, stretches):
    med = lambda xs: round(float(np.median(xs)), 4) if xs else None  # noqa: E731
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    acc = [s["accuracy"] for s in strokes if s["accuracy"] is not None]
    stray = [s["stray"] for s in strokes if s["stray"] is not None]
    res = dict(
        strokes=len(strokes),
        coverage_median=med([s["coverage"] for s in strokes]),
        accuracy_median_px=med(acc),
        stray_median=med(stray),
        started_pct=pct(sum(s["started"] for s in strokes), len(strokes)),
        finished_pct=pct(sum(s["finished"] for s in strokes), len(strokes)),
        start_and_finish_pct=pct(sum(s["started"] and s["finished"] for s in strokes), len(strokes)),
        ms_median=med([s["ms"] for s in strokes if s["ms"] is not None]),
        jerk_median=med([s["jerk"] for s in strokes if s["jerk"] is not None]),
        quiet_pen_pct=pct(sum(not q["pen"] for q in stretches), len(stretches)),
        quiet_move_pct=pct(sum(not q["move"] for q in stretches), len(stretches)),
        stretches=len(stretches))
    res["by_shape"] = {k: dict(n=sum(s["kind"] == k for s in strokes),
                               coverage=med([s["coverage"] for s in strokes if s["kind"] == k]),
                               accuracy=med([s["accuracy"] for s in strokes if s["kind"] == k and
                                             s["accuracy"] is not None]),
                               start_finish_pct=pct(sum(s["started"] and s["finished"] for s in strokes
                                                        if s["kind"] == k), sum(s["kind"] == k for s in strokes)))
                       for k in SHAPES}
    return res


def oracle(frames, on, off, worlds):
    out = [w.teacher() for w in worlds]
    return (np.array([o[0] for o in out], dtype=bool), np.array([o[1] for o in out], dtype=np.float64),
            np.array([o[2] for o in out], dtype=bool))


def net_policy(net, dev, B):
    h = [torch.zeros(1, B, H, device=dev)]

    @torch.no_grad()
    def policy(frames, on, off, worlds):
        x = torch.from_numpy(inputs(frames, on, off, worlds)).to(dev)[:, None]
        lm, v, lp, h[0] = net(x, h[0])
        return (lm[:, 0] > 0).cpu().numpy(), v[:, 0].double().cpu().numpy(), (lp[:, 0] > 0).cpu().numpy()
    return policy


def test(seed, dev, net=None, B=200, T=1500):
    if net is None:
        saved = torch.load(ckpt_path(seed), map_location=dev, weights_only=False)
        net = DrawNet(seed).to(dev)
        net.load_state_dict(saved["model"])
    net.eval()
    t0 = time.perf_counter()
    res = run_bench(net_policy(net, dev, B), B, T)
    res.update(seed=seed, trainable=trainable(net), test_streams=B, test_seconds=T * 0.02,
               run_seconds=round(time.perf_counter() - t0, 1))
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"draw_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[draw s{seed}] {json.dumps({k: v for k, v in res.items() if k != 'by_shape'})}", flush=True)
    return res


def digest():
    rows = []
    ref = OUT / "test" / "teacher.json"
    L = ["V10, FIRST STROKES (vision_draw.py; pass_marks_v10_first_strokes.txt). 200 test streams of 30 s, bench seed 7.",
         "who      | strokes  coverage  accuracy px  stray   start+finish%  quiet pen%  quiet move%  ms     jerk"]
    if ref.exists():
        r = json.loads(ref.read_text())
        L.append(f"teacher  | {r['strokes']:6d}   {r['coverage_median']}   {r['accuracy_median_px']}       "
                 f"{r['stray_median']}  {r['start_and_finish_pct']}          {r['quiet_pen_pct']}      "
                 f"{r['quiet_move_pct']}      {r['ms_median']}  {r['jerk_median']}")
    d1, d2, d3 = [], [], []
    for s in (1, 2, 3):
        f = OUT / "test" / f"draw_s{s}.json"
        if not f.exists():
            L.append(f"seed {s}   | missing")
            d1.append(False), d2.append(False), d3.append(False)
            continue
        r = json.loads(f.read_text())
        rows.append(r)
        L.append(f"seed {s}   | {r['strokes']:6d}   {r['coverage_median']}   {r['accuracy_median_px']}       "
                 f"{r['stray_median']}  {r['start_and_finish_pct']}          {r['quiet_pen_pct']}      "
                 f"{r['quiet_move_pct']}      {r['ms_median']}  {r['jerk_median']}")
        d1.append(r["coverage_median"] is not None and r["coverage_median"] >= 0.90 and
                  r["accuracy_median_px"] is not None and r["accuracy_median_px"] <= 1.0)
        d2.append(r["stray_median"] is not None and r["stray_median"] <= 0.05 and r["quiet_pen_pct"] is not None and
                  r["quiet_pen_pct"] >= 95.0)
        d3.append(r["start_and_finish_pct"] is not None and r["start_and_finish_pct"] >= 90.0)
    L.append(f"D1 (traces: median coverage >= 90%, median accuracy <= 1.0 px): {'PASS' if all(d1) else 'FAIL'} {d1} "
             f"(prediction 55%)")
    L.append(f"D2 (clean: median stray <= 5%, pen never down in >= 95% of stretches with no guide): "
             f"{'PASS' if all(d2) else 'FAIL'} {d2} (prediction 65%)")
    L.append(f"D3 (starts within 2 px and finishes within 3 px on >= 90% of strokes): {'PASS' if all(d3) else 'FAIL'} "
             f"{d3} (prediction 50%)")
    L += ["", "By shape (coverage / accuracy px / start+finish %), seeds 1-3:"]
    for k in SHAPES:
        L.append(f"  {k:9s} " + " | ".join(f"{r['by_shape'][k]['coverage']} / {r['by_shape'][k]['accuracy']} / "
                                          f"{r['by_shape'][k]['start_finish_pct']}" for r in rows))
    for s in (1, 2, 3):
        f = OUT / "train" / f"draw_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = {e["update"]: e for e in tr["log"]}
            a, b = lg.get(tr["updates"] - 500, {}), lg.get(tr["updates"], {})
            L.append(f"seed {s} training: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move "
                     f"loss {a.get('move_loss')} -> {b.get('move_loss')}, pen {a.get('pen_loss')} -> "
                     f"{b.get('pen_loss')} over the last 500 updates")
    text = "\n".join(L) + "\n"
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


# ------------------------------------------------------------------------------------ checks
def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. guide and ink drawn where they should be; a pen that is up leaves no ink
    g = Path_(np.array([[20.5, 20.5], [40.5, 20.5]]))
    ys, xs = np.nonzero(g.mask)
    good_g = int(g.mask.sum()) == 44 and set(ys.tolist()) == {20, 21} and xs.min() == 20 and xs.max() == 41
    w = DrawWorld(np.random.default_rng(1))
    w.phase, w.timer = "idle", 10**9
    w.pos = np.array([60.5, 60.5])
    w.step(True, np.array([6.0, 0.0]), True, practice=False)
    ys2, xs2 = np.nonzero(w.ink)
    good_i = int(w.ink.sum()) == 16 and set(ys2.tolist()) == {60, 61} and xs2.min() == 60 and xs2.max() == 67
    n0 = int(w.ink.sum())
    w.step(True, np.array([0.0, 5.0]), False, practice=False)
    good_u = int(w.ink.sum()) == n0
    say("1. guide and ink drawn within 1 px of the path; an up pen leaves no ink", good_g and good_i and good_u,
        f"(guide {int(g.mask.sum())} px, ink {n0} px, after an up move {int(w.ink.sum())})")
    # 2. a new guide fires the periphery along most of its length
    worst, silent = 1.0, 0
    for i in range(300):
        w = DrawWorld(np.random.default_rng(300 + i))
        w.phase, w.timer = "idle", 1
        w.pos = np.array([2.0, 2.0]) if i % 2 else np.array([125.0, 125.0])
        r = ve.PRetina(1)
        r.reset(0, w.render())
        w.step(False, np.zeros(2), False, practice=False)            # the guide appears
        if w.guide is None:
            continue
        on, off = r(w.render()[None])
        ev_blocks = (on + off)[0] > 0
        covered = w.guide.mask.reshape(P, ve.D, P, ve.D).sum(axis=(1, 3)) >= 6     # >= 6 of a block's 16 pixels
        share = float((ev_blocks & covered).sum()) / max(int(covered.sum()), 1)
        worst = min(worst, share)
        silent += int(ev_blocks.sum() == 0)
    say("2. a new guide fires the periphery: some events for every guide, and every block it covers by >= 6 of 16 "
        "pixels", silent == 0 and worst == 1.0, f"({silent} silent; worst share of such blocks firing {worst:.2f})")
    # 3. the teacher in the loop
    res = run_bench(oracle, B=60, T=1500)
    good = (res["coverage_median"] >= 0.98 and res["accuracy_median_px"] <= 0.5 and res["stray_median"] <= 0.01 and
            res["start_and_finish_pct"] == 100.0 and res["quiet_pen_pct"] == 100.0)
    say("3. teacher in the loop", good, json.dumps({k: v for k, v in res.items() if k != "by_shape"}))
    print("   by shape:", json.dumps(res["by_shape"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    full = run_bench(oracle, B=200, T=1500)
    (OUT / "test" / "teacher.json").write_text(json.dumps(full, indent=1))
    # 4. a pen that never moves draws nothing and keeps quiet
    res = run_bench(lambda fr, on, off, ws: (np.zeros(len(ws), bool), np.zeros((len(ws), 2)), np.zeros(len(ws), bool)),
                    B=40, T=1500)
    say("4. never moves: no strokes finished, all quiet", res["finished_pct"] in (0.0, None) and
        res["quiet_pen_pct"] == 100.0 and res["quiet_move_pct"] == 100.0, json.dumps(
            {k: v for k, v in res.items() if k != "by_shape"}))
    # 5. practice windows and a few updates (finite loss)
    torch.manual_seed(1)
    net = DrawNet(1).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    pr = Practice(8, 1)
    h = torch.zeros(1, 8, H, device=dev)
    t = time.perf_counter()
    losses = []
    for u in range(6):
        X, mv, vel, pn, reset = pr.window(128, 0.0, net, h, 0.5 if u >= 3 else 0.0)
        X, mv, vel, pn = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, pn))
        loss, _, _, _, _, _, hn = loss_of(net, X, mv, vel, pn, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss.detach()))
    say("5. 6 updates of 8 x 128 ticks", all(math.isfinite(v) for v in losses) and X.shape[-1] == N_IN,
        f"(losses {[round(v, 3) for v in losses]}, {time.perf_counter() - t:.1f} s, {trainable(net):,} trainable, "
        f"pen down in {100 * float(pn.mean()):.1f}% of ticks)")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "all", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        digest()
        return 0
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} draw seed {o.seed} on {dev}", flush=True)
    net = None
    if o.cmd in ("train", "all"):
        net = train(o.seed, dev, o.updates)
    if o.cmd in ("test", "all"):
        test(o.seed, dev, net=net)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
