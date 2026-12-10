"""Seeing the screen as a stream (pass_marks_vision.txt; proposal_event_vision.md). 11 December.

A made-up 32 x 32 screen, one endless stream per row in 20 ms ticks. Three ways of seeing it:
  frames  every pixel's brightness, every tick (the owner's "every pixel into one state")
  events  brighter/darker pulses from an event-camera pixel model (logarithm, a step of 0.15, the level moving by
          one step a pulse), so a still screen sends nothing
  look    one full frame at power-on, then events
A GRU (384 inner numbers) says every tick: move or stay, how far (x, y), and where the cursor is (x, y).
Practice follows a teacher (with small random pushes); the tests run closed loop from blank: the network's own
"move" moves the cursor it sees.

  python vision.py check                         the pixel model and the test bench, no network
  python vision.py train --mode frames --seed 1
  python vision.py test --mode frames --seed 1
  --dagger   (11 Dec, 9:15 am, the declared revision) the network drives its own cursor in practice with a chance
             rising to 0.8; the answers are still the teacher's, for the state reached
"""
from __future__ import annotations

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
OUT = HERE / "results" / "vision"
WORK = Path.home() / "Documents" / "data" / "vision"      # networks: beside the repository, never in it

W = 32                      # the screen is W x W pixels
THETA = 0.15                # one event step, in log brightness
EPS = 0.02                  # dark floor before the logarithm
MAX_COUNT = 4               # events of one pixel in one tick, at most
BG, CURSOR, TARGET = 0.5, 0.95, 0.05
VMAX = 2.5                  # pixels a tick, the fastest move
GAIN = 0.25                 # the teacher moves this share of the distance left each tick
STOP = 0.5                  # the teacher stops this close to the target's centre
HIT = 1.5                   # a hit: the cursor's centre this close to the target's
TAG = ""                    # "_dagger" with --dagger
TARGET_AT_POWER_ON = 0.3
MODES = {"frames": W * W, "events": 2 * W * W, "look": 3 * W * W}
H = 384


# ------------------------------------------------------------------------------------ the screen
class World:
    """One stream's screen and what happens on it. step() moves the world on one tick."""

    def __init__(self, rng):
        self.rng = rng
        self.power_on()

    def power_on(self):
        r = self.rng
        self.wins = [self._window() for _ in range(int(r.integers(2, 5)))]
        self.pos = r.uniform(2.0, 29.0, 2)
        self.target = None                  # top-left corner of the 4 x 4 target
        self.phase, self.timer, self.react = "idle", int(r.integers(50, 201)), 0
        self.since_target = 0
        self.path = None
        self.user_end = None                # the tick count at the end of the person's last move
        self.ticks = 0
        self.event = "power_on"
        if r.random() < TARGET_AT_POWER_ON:
            self._new_target()

    def _window(self):
        r = self.rng
        x0, y0 = (int(v) for v in r.integers(0, W - 4, 2))
        w, h = (int(v) for v in r.integers(4, 15, 2))
        return [x0, y0, w, h, float(r.uniform(0.2, 0.8))]

    def _new_target(self):
        r = self.rng
        for _ in range(50):
            a = r.integers(1, W - 5, 2).astype(float)
            if np.linalg.norm(a + 1.5 - self.pos) >= 6.0:
                break
        self.target = a
        self.phase, self.react, self.since_target = "reach", int(r.integers(10, 16)), 0

    def centre(self):
        return self.target + 1.5

    def render(self):
        f = np.full((W, W), BG, dtype=np.float32)
        for x0, y0, w, h, sh in self.wins:
            f[y0:y0 + h, x0:x0 + w] = sh
        if self.target is not None:
            ax, ay = int(self.target[0]), int(self.target[1])
            f[ay:ay + 4, ax:ax + 4] = TARGET
        cx, cy = int(round(self.pos[0])), int(round(self.pos[1]))
        f[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = CURSOR
        return f

    def teacher(self):
        """(move, velocity) the teacher wants at the current state."""
        if self.target is None or self.react > 0:
            return 0, np.zeros(2)
        d = self.centre() - self.pos
        dist = float(np.linalg.norm(d))
        if dist <= STOP:
            return 0, np.zeros(2)
        v = d * GAIN
        sp = float(np.linalg.norm(v))
        if sp > VMAX:
            v = v * (VMAX / sp)
        return 1, v

    def step(self, move=None, v=None, practice=True):
        """One tick. practice: the cursor follows the teacher (plus small random pushes); otherwise it follows
        (move, v), the network's command, except while the person is moving it."""
        r = self.rng
        self.ticks += 1
        self.event = None
        if practice:
            tm, tv = self.teacher()
            if tm:
                self.pos = self.pos + tv + r.normal(0.0, 0.2, 2)
            if self.target is not None and r.random() < 0.03:
                self.pos = self.pos + r.normal(0.0, 2.0, 2)
        elif move and self.phase != "user":
            n = float(np.linalg.norm(v))
            self.pos = self.pos + (v * (VMAX / n) if n > VMAX else v)
        self.pos = np.clip(self.pos, 1.0, W - 2.0)
        if self.phase == "idle":
            self.timer -= 1
            if self.timer <= 0:
                k = r.random()
                if k < 0.45:
                    self._new_target()
                    self.event = "target"
                elif k < 0.80:
                    d = int(r.integers(15, 51))
                    self.path = (self.pos.copy(), r.uniform(2.0, 29.0, 2), d, 0)
                    self.phase = "user"
                    self.event = "user"
                else:
                    self._distract()
                    self.timer = int(r.integers(50, 201))
                    self.event = "distract"
        elif self.phase == "user":
            p0, p1, d, i = self.path
            i += 1
            s = i / d
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.pos = p0 + (p1 - p0) * s
            self.path = (p0, p1, d, i)
            if i >= d:
                self.phase, self.timer, self.user_end = "idle", int(r.integers(50, 201)), self.ticks
                self.event = "user_end"
        elif self.phase in ("reach", "hold"):
            self.since_target += 1
            if self.react > 0:
                self.react -= 1
            dist = float(np.linalg.norm(self.centre() - self.pos))
            if self.phase == "reach" and dist <= (STOP if practice else HIT):
                self.phase, self.timer = "hold", int(r.integers(25, 51))
                self.event = "hit"
            elif self.phase == "hold":
                self.timer -= 1
                if self.timer <= 0:
                    self.target = None
                    self.phase, self.timer = "idle", int(r.integers(50, 201))
                    self.event = "target_gone"
            elif not practice and self.since_target > 150:          # 3 s: the target goes, missed
                self.target = None
                self.phase, self.timer = "idle", int(r.integers(50, 201))
                self.event = "target_missed"

    def _distract(self):
        r = self.rng
        k = r.random()
        if k < 0.35 and len(self.wins) < 5:
            self.wins.append(self._window())
        elif k < 0.7 and len(self.wins) > 1:
            self.wins.pop(int(r.integers(0, len(self.wins))))
        else:
            self.wins[int(r.integers(0, len(self.wins)))][4] = float(r.uniform(0.2, 0.8))


class Retina:
    """Event-camera pixels for B screens: each sends a brighter (on) or darker (off) pulse every time its log
    brightness has moved THETA from its level, and its level moves THETA a pulse (so a slow fade still fires)."""

    def __init__(self, B):
        self.ref = np.zeros((B, W, W), dtype=np.float32)

    def reset(self, b, frame):
        self.ref[b] = np.log(frame + EPS)

    def __call__(self, frames):
        L = np.log(frames + EPS)
        n = np.trunc((L - self.ref) / THETA)
        self.ref += n * THETA
        on = np.clip(n, 0, MAX_COUNT)
        off = np.clip(-n, 0, MAX_COUNT)
        return on.astype(np.float32), off.astype(np.float32)


def inputs(mode, frames, on, off, fresh):
    """(B, I) inputs of one tick. fresh: (B,) rows that powered on this tick (the look lane shows their frame)."""
    B = frames.shape[0]
    f = (frames - BG).reshape(B, -1)
    if mode == "frames":
        return f
    ev = np.concatenate([on.reshape(B, -1), off.reshape(B, -1)], 1)
    if mode == "events":
        return ev
    return np.concatenate([ev, f * fresh[:, None]], 1)


# ------------------------------------------------------------------------------------ the network
class VisionNet(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.mode = mode
        self.gru = nn.GRU(MODES[mode], H, batch_first=True)
        self.head = nn.Linear(H, 5)          # move (a logit), velocity x y, position x y

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        z = self.head(o)
        move = z[..., 0]
        v = VMAX * torch.tanh(z[..., 1:3])
        pos = (W / 2) * (1.0 + torch.tanh(z[..., 3:5]))
        return move, v, pos, h


def trainable(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


# ------------------------------------------------------------------------------------ practice
class Practice:
    """B endless practice streams, cut into windows of T ticks."""

    def __init__(self, B, seed, mode):
        self.rng = np.random.default_rng([seed, 11])
        self.worlds = [World(np.random.default_rng([seed, 12, b])) for b in range(B)]
        self.retina = Retina(B)
        self.mode = mode
        self.fresh = np.ones(B, dtype=np.float32)
        for b, w in enumerate(self.worlds):
            self.retina.reset(b, w.render())

    def window(self, T, reset_p, net=None, h=None, p_net=0.0):
        """net, h, p_net (--dagger): each stream is driven by the network (from its carried state h) with chance
        p_net, under the test's rules; the answers are the teacher's for the state reached."""
        B = len(self.worlds)
        reset = self.rng.random(B) < reset_p
        drive = (self.rng.random(B) < p_net) if net is not None else np.zeros(B, dtype=bool)
        if drive.any():
            hg = h * torch.from_numpy(~reset).to(h.device).float()[None, :, None]
        for b in np.nonzero(reset)[0]:
            self.worlds[b].power_on()
            self.retina.reset(b, self.worlds[b].render())
            self.fresh[b] = 1.0
        X = np.zeros((B, T, MODES[self.mode]), dtype=np.float32)
        mv = np.zeros((B, T), dtype=np.float32)
        vel = np.zeros((B, T, 2), dtype=np.float32)
        pos = np.zeros((B, T, 2), dtype=np.float32)
        for t in range(T):
            frames = np.stack([w.render() for w in self.worlds])
            on, off = self.retina(frames)
            X[:, t] = inputs(self.mode, frames, on, off, self.fresh)
            self.fresh[:] = 0.0
            if drive.any():
                with torch.no_grad():
                    lm, vv, _, hg = net(torch.from_numpy(X[:, t]).to(hg.device)[:, None], hg)
                nm, nv = (lm[:, 0] > 0).cpu().numpy(), vv[:, 0].double().cpu().numpy()
            for b, w in enumerate(self.worlds):
                m, v = w.teacher()
                mv[b, t], vel[b, t], pos[b, t] = m, v, w.pos
                if drive[b]:
                    w.step(bool(nm[b]), nv[b], practice=False)
                else:
                    w.step(practice=True)
        return X, mv, vel, pos, reset


def ckpt_path(mode, seed):
    return WORK / f"vision_{mode}{TAG}_s{seed}.pt"


def train(mode, seed, dev, updates=3000, B=32, T=512, lr0=1e-3, reset_p=0.05, dagger=False):
    torch.manual_seed(seed)
    net = VisionNet(mode, seed).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = Practice(B, seed, mode)
    h = torch.zeros(1, B, H, device=dev)
    print(f"vision {mode} s{seed}: {trainable(net):,} trainable; {updates} updates of {B} streams x {T} ticks",
          flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000) if dagger else 0.0
        X, mv, vel, pos, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        X, mv, vel, pos = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, pos))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        lm, lv, lp, hn = net(X, h)
        l_move = F.binary_cross_entropy_with_logits(lm, mv)
        l_vel = (((lv - vel) / VMAX) ** 2).sum(-1).mul(mv).sum() / mv.sum().clamp(min=1.0)
        l_pos = (((lp - pos) / (W / 2)) ** 2).sum(-1).mean()
        loss = l_move + 4.0 * l_vel + 4.0 * l_pos
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            said = (lm > 0).float()
            recent.append([float(l_move), float(l_vel), float(l_pos),
                           float((said == mv).float().mean()),
                           float(((lp - pos).norm(dim=-1)).mean())])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(a[0], 4), vel_loss=round(a[1], 4), pos_loss=round(a[2], 4),
                            move_right_pct=round(100 * a[3], 2), pos_err_px=round(a[4], 3)))
            print(f"{time.strftime('%H:%M:%S')} update {u + 1:5d}/{updates}  move {a[0]:.4f} ({100 * a[3]:.2f}% right)  "
                  f"velocity {a[1]:.4f}  position {a[4]:.2f} px  {(time.perf_counter() - t0) / (u + 1):.2f} s/update",
                  flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), mode=mode, seed=seed, log=log), ckpt_path(mode, seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"{mode}{TAG}_s{seed}.json").write_text(json.dumps(dict(
        mode=mode, seed=seed, dagger=dagger, trainable=trainable(net), updates=updates, streams=B, ticks=T, lr=lr0,
        reset=reset_p,
        seconds=time.perf_counter() - t0, log=log), indent=1))
    print("trained", flush=True)


# ------------------------------------------------------------------------------------ the tests
def run_bench(policy, B=200, T=1500, seed=7, record=None):
    """Closed loop from blank: B test streams of T ticks. policy(frames, on, off, fresh, worlds) -> (move (B,) bool,
    v (B, 2), pos (B, 2)). Returns the marks' numbers."""
    worlds = [World(np.random.default_rng([seed, 99, b])) for b in range(B)]
    retina = Retina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    fresh = np.ones(B, dtype=np.float32)
    err_user, err_rest, err_on, floor_user, floor_rest, floor_on = [], [], [], [], [], []
    last_change = np.array([w.pos.copy() for w in worlds])     # the floor's guess, from the latest changes
    moved = np.zeros(B, dtype=bool)                             # has the cursor moved since power-on?
    targets = []                                                # per target: start tick, hit tick, at power-on, path
    cur = [None] * B
    stretch = [dict(start=0, quiet=True) if w.target is None else None for w in worlds]
    stretches = []
    for b, w in enumerate(worlds):
        if w.target is not None:
            cur[b] = dict(t0=0, hit=None, power_on=True, start=w.pos.copy(), length=0.0, began=None)
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        on, off = retina(frames)
        mv, v, pos = policy(frames, on, off, fresh, worlds)
        fresh[:] = 0.0
        ev = (on + off).sum((1, 2))
        for b, w in enumerate(worlds):
            if ev[b] > 0:
                ys, xs = np.nonzero((on[b] + off[b]) > 0)
                last_change[b] = (xs.mean(), ys.mean())
            e = float(np.linalg.norm(pos[b] - w.pos))
            fl = float(np.linalg.norm(last_change[b] - w.pos))
            if w.phase == "user":
                err_user.append(e)
                floor_user.append(fl)
            elif (w.phase == "idle" and w.user_end is not None and 100 <= w.ticks - w.user_end <= 250
                  and w.target is None):
                err_rest.append(e)
                floor_rest.append(fl)
            if not moved[b] and t < 50:
                err_on.append(e)
                floor_on.append(fl)
            if stretch[b] is not None and mv[b]:
                stretch[b]["quiet"] = False
            before = w.pos.copy()
            w.step(bool(mv[b]), v[b], practice=False)
            if np.linalg.norm(w.pos - before) > 0:
                moved[b] = True
            c = cur[b]
            if c is not None:
                c["length"] += float(np.linalg.norm(w.pos - before))
                if c["began"] is None and mv[b]:
                    c["began"] = t
                if w.event == "hit":
                    c["hit"] = t + 1 - c["t0"]
                    c["direct"] = float(np.linalg.norm(w.pos - c["start"])) / max(c["length"], 1e-6)
            if w.event == "target":
                if stretch[b] is not None:
                    stretches.append(stretch[b])
                    stretch[b] = None
                cur[b] = dict(t0=t + 1, hit=None, power_on=False, start=w.pos.copy(), length=0.0, began=None)
            elif w.event in ("target_gone", "target_missed"):
                targets.append(cur[b])
                cur[b] = None
                stretch[b] = dict(start=t + 1, quiet=True)
    for b in range(B):
        if stretch[b] is not None and T - stretch[b]["start"] >= 50:
            stretches.append(stretch[b])
        if cur[b] is not None and (cur[b]["hit"] is not None or T - cur[b]["t0"] >= 100):
            targets.append(cur[b])

    def hits(ts):
        return [c for c in ts if c["hit"] is not None and c["hit"] <= 100]

    later = [c for c in targets if not c["power_on"]]
    first = [c for c in targets if c["power_on"]]
    times = [c["hit"] * 20 for c in hits(later)]
    direct = [c["direct"] for c in hits(later) if "direct" in c]
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    return dict(
        V1_err_moving_px=mean(err_user), V1_err_after_stop_px=mean(err_rest), V1_err_power_on_px=mean(err_on),
        floor_moving_px=mean(floor_user), floor_after_stop_px=mean(floor_rest), floor_power_on_px=mean(floor_on),
        V2_hit_within_2s_pct=pct(len(hits(later)), len(later)), V2_targets=len(later),
        V2_median_ms=float(np.median(times)) if times else None, V2_directness=mean(direct),
        V2s_hit_within_2s_pct=pct(len(hits(first)), len(first)), V2s_targets=len(first),
        V3_quiet_pct=pct(sum(s["quiet"] for s in stretches), len(stretches)), V3_stretches=len(stretches))


def oracle(frames, on, off, fresh, worlds):
    """The test bench's own check: the teacher's commands and the true position."""
    out = [w.teacher() for w in worlds]
    return (np.array([o[0] for o in out], dtype=bool), np.array([o[1] for o in out]),
            np.array([w.pos for w in worlds]))


def net_policy(net, dev, B):
    h = [torch.zeros(1, B, H, device=dev)]

    @torch.no_grad()
    def policy(frames, on, off, fresh, worlds):
        x = torch.from_numpy(inputs(net.mode, frames, on, off, fresh)).to(dev)[:, None]
        lm, v, pos, h[0] = net(x, h[0])
        return (lm[:, 0] > 0).cpu().numpy(), v[:, 0].double().cpu().numpy(), pos[:, 0].double().cpu().numpy()
    return policy


def test(mode, seed, dev, B=200, T=1500):
    saved = torch.load(ckpt_path(mode, seed), map_location=dev, weights_only=False)
    net = VisionNet(mode, seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    t0 = time.perf_counter()
    res = run_bench(net_policy(net, dev, B), B, T)
    res.update(mode=mode + TAG, seed=seed, test_streams=B, test_seconds=T * 0.02, run_seconds=time.perf_counter() - t0)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"{mode}{TAG}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[vision {mode}{TAG} s{seed}] {json.dumps(res)}", flush=True)


# ------------------------------------------------------------------------------------ checks
def check():
    ok = True
    # 1. a still screen sends nothing
    w = World(np.random.default_rng(1))
    w.phase, w.timer, w.target = "idle", 10**9, None
    r = Retina(1)
    r.reset(0, w.render())
    n = 0
    for _ in range(100):
        on, off = r(w.render()[None])
        n += int((on + off).sum())
    good = n == 0
    ok &= good
    print(f"1. still screen, 100 ticks: {n} events  {'PASS' if good else 'FAIL'}")
    # 2. a slow fade fires steadily, and the events add up to the change
    r = Retina(1)
    f = np.full((1, W, W), 0.2, dtype=np.float32)
    r.reset(0, f[0])
    total, ticks_with = 0.0, 0
    for i in range(500):
        f = np.full((1, W, W), 0.2 + 0.6 * (i + 1) / 500, dtype=np.float32)
        on, off = r(f)
        total += float(on[0, 0, 0] - off[0, 0, 0])
        ticks_with += int(on[0, 0, 0] > 0)
    want = (math.log(0.8 + EPS) - math.log(0.2 + EPS)) / THETA
    good = abs(total - want) < 1.0 and ticks_with >= 5
    ok &= good
    print(f"2. fade 0.2 -> 0.8 over 10 s: {total:.0f} brighter pulses (change / step = {want:.2f}), on "
          f"{ticks_with} ticks  {'PASS' if good else 'FAIL'}")
    # 3. the bench with the teacher in the loop: hits everything, never moves without a target, position exact
    res = run_bench(oracle, B=100, T=1500)
    good = (res["V2_hit_within_2s_pct"] == 100.0 and res["V2s_hit_within_2s_pct"] == 100.0
            and res["V3_quiet_pct"] == 100.0 and res["V1_err_moving_px"] == 0.0)
    ok &= good
    print(f"3. teacher in the loop: {json.dumps(res)}  {'PASS' if good else 'FAIL'}")
    # 4. a policy that never moves: no hits, all quiet
    res = run_bench(lambda fr, on, off, fresh, ws: (np.zeros(len(ws), bool), np.zeros((len(ws), 2)),
                                                     np.full((len(ws), 2), W / 2)), B=50, T=1500)
    good = res["V2_hit_within_2s_pct"] == 0.0 and res["V3_quiet_pct"] == 100.0
    ok &= good
    print(f"4. never moves: hits {res['V2_hit_within_2s_pct']}%, quiet {res['V3_quiet_pct']}%  "
          f"{'PASS' if good else 'FAIL'}")
    # 5. practice windows: sizes, how often the teacher moves, events per tick
    for mode in MODES:
        pr = Practice(4, 1, mode)
        t = time.perf_counter()
        X, mv, vel, pos, _ = pr.window(512, 0.0)
        print(f"5. {mode}: window {X.shape}, teacher moving {100 * mv.mean():.1f}% of ticks, "
              f"inputs non-zero {100 * (X != 0).mean():.2f}%, {time.perf_counter() - t:.2f} s for 4 x 512 ticks; "
              f"network {trainable(VisionNet(mode, 1)):,} trainable")
    print("ALL PASS" if ok else "SOMETHING FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "all"))
    ap.add_argument("--mode", default="frames", choices=tuple(MODES))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-mem-gb", type=float, default=0.0)
    ap.add_argument("--dagger", action="store_true", help="the network drives in practice (the declared revision)")
    o = ap.parse_args()
    global TAG
    TAG = "_dagger" if o.dagger else ""
    dev = o.device if (o.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "check":
        return check()
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} {o.mode}{TAG} seed {o.seed}", flush=True)
    if o.cmd in ("train", "all"):
        train(o.mode, o.seed, dev, o.updates, dagger=o.dagger)
    if o.cmd in ("test", "all"):
        test(o.mode, o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
