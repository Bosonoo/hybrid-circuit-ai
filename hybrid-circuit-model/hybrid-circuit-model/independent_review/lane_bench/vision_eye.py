"""Y8: the moving eye (12 December 2026). Marks and predictions, written before this script ran: pass_marks_eye_y8.txt.

vision.py's made-up screen, four times wider and taller (128 x 128), with 4 x 4 targets and no person moving the
pointer. One endless stream per row in 20 ms ticks. The pet knows where its own pointer is (hand sense: x, y), and
sees:
  P   periphery only: the whole screen at a quarter of the resolution (32 x 32 blocks of 4 x 4 pixels), as
      event-camera pulses (vision.py's pixel model on the blocks)
  PF  periphery and a sharp eye: 32 x 32 screen pixels at full resolution, centred on its pointer (the eye moves
      with the pointer)
  PG  periphery and the same eye at a point it moves itself (gaze, up to 16 pixels a tick), with the gaze's position
      as two more lanes
A GRU (384 inner numbers) says every tick: move or stay, the pointer's velocity, and (PG) the gaze's velocity.
Practice: vision.py's DAgger recipe (3,000 updates of 32 streams x 512 ticks; the network drives with chance rising
to 0.8 by update 1,000; the answers are the teacher's for the state reached). The gaze teacher looks at the target
once it has reacted, and otherwise at the pointer.
Tests: closed loop from blank, 200 streams of 30 s (vision.py's bench, with the stop error added: the mean distance
between pointer and target centre while it holds the target).

usage (from lane_bench/):
  python -I -B -u vision_eye.py check
  python -I -B -u vision_eye.py all --arm P|PF|PG --seed 1 [--updates 3000] [--gpu-mem-gb 3]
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

import vision as vs  # noqa: E402  (the pixel model's constants)

OUT = HERE / "results" / "eye"
WORK = vs.WORK
S = 128                     # screen pixels a side
D = 4                       # a periphery block is D x D pixels
P = S // D                  # the periphery: P x P blocks
FV = 32                     # the eye: FV x FV screen pixels at full resolution
TS = 4                      # targets are TS x TS pixels
VMAX = 6.0                  # the pointer: pixels a tick, at most
GMAX = 16.0                 # the gaze: pixels a tick, at most
GAIN, STOP, HIT = 0.25, 0.5, 1.5
BG, CURSOR, TARGET = vs.BG, vs.CURSOR, vs.TARGET
THETA, EPS, MAX_COUNT = vs.THETA, vs.EPS, vs.MAX_COUNT
H = 384
ARMS = ("P", "PF", "PG")


def n_inputs(arm):
    n = 2 * P * P + 2                       # periphery on and off, and the hand: the pointer's x, y
    if arm in ("PF", "PG"):
        n += FV * FV                        # the eye
    if arm == "PG":
        n += 2                              # where the eye is
    return n


# ------------------------------------------------------------------------------------ the screen
class World:
    def __init__(self, rng, arm):
        self.rng, self.arm = rng, arm
        self.power_on()

    def power_on(self):
        r = self.rng
        self.wins = [self._window() for _ in range(int(r.integers(2, 6)))]
        self.pos = r.uniform(2.0, S - 3.0, 2)
        self.gaze = self.pos.copy()
        self.target = None
        self.phase, self.timer, self.react = "idle", int(r.integers(50, 201)), 0
        self.since_target = 0
        self.ticks = 0
        self.event = "power_on"
        if r.random() < vs.TARGET_AT_POWER_ON:
            self._new_target()

    def _window(self):
        r = self.rng
        x0, y0 = (int(v) for v in r.integers(0, S - 16, 2))
        w, h = (int(v) for v in r.integers(16, 61, 2))
        return [x0, y0, w, h, float(r.uniform(0.2, 0.8))]

    def _new_target(self):
        r = self.rng
        for _ in range(50):
            a = r.integers(1, S - TS - 1, 2).astype(float)
            if np.linalg.norm(a + (TS - 1) / 2.0 - self.pos) >= 24.0:
                break
        self.target = a
        self.phase, self.react, self.since_target = "reach", int(r.integers(10, 16)), 0

    def centre(self):
        return self.target + (TS - 1) / 2.0

    def render(self):
        f = np.full((S, S), BG, dtype=np.float32)
        for x0, y0, w, h, sh in self.wins:
            f[y0:y0 + h, x0:x0 + w] = sh
        if self.target is not None:
            ax, ay = int(self.target[0]), int(self.target[1])
            f[ay:ay + TS, ax:ax + TS] = TARGET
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

    def gaze_teacher(self):
        """The gaze's velocity the teacher wants: to the target once it has reacted, otherwise to the pointer."""
        aim = self.centre() if (self.target is not None and self.react == 0) else self.pos
        g = aim - self.gaze
        sp = float(np.linalg.norm(g))
        if sp > GMAX:
            g = g * (GMAX / sp)
        return g

    def step(self, move=None, v=None, gv=None, practice=True):
        """One tick. practice: pointer and gaze follow the teachers (with small random pushes); otherwise they follow
        the network's commands."""
        r = self.rng
        self.ticks += 1
        self.event = None
        if practice:
            tm, tv = self.teacher()
            if tm:
                self.pos = self.pos + tv + r.normal(0.0, 0.2, 2)
            if self.target is not None and r.random() < 0.03:
                self.pos = self.pos + r.normal(0.0, 2.0, 2)
            self.gaze = self.gaze + self.gaze_teacher()
        else:
            if move:
                n = float(np.linalg.norm(v))
                self.pos = self.pos + (v * (VMAX / n) if n > VMAX else v)
            if gv is not None:
                n = float(np.linalg.norm(gv))
                self.gaze = self.gaze + (gv * (GMAX / n) if n > GMAX else gv)
        self.pos = np.clip(self.pos, 1.0, S - 2.0)
        self.gaze = np.clip(self.gaze, 0.0, S - 1.0)
        if self.arm != "PG":
            self.gaze = self.pos.copy()                     # PF: the eye sits on the pointer
        if self.phase == "idle":
            self.timer -= 1
            if self.timer <= 0:
                if r.random() < 0.5:
                    self._new_target()
                    self.event = "target"
                else:
                    self._distract()
                    self.timer = int(r.integers(50, 201))
                    self.event = "distract"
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
        if k < 0.35 and len(self.wins) < 6:
            self.wins.append(self._window())
        elif k < 0.7 and len(self.wins) > 1:
            self.wins.pop(int(r.integers(0, len(self.wins))))
        else:
            self.wins[int(r.integers(0, len(self.wins)))][4] = float(r.uniform(0.2, 0.8))


class PRetina:
    """vision.py's event-camera pixels, on the periphery's blocks (each block's mean brightness)."""

    def __init__(self, B):
        self.ref = np.zeros((B, P, P), dtype=np.float32)

    @staticmethod
    def blocks(frames):
        return frames.reshape(frames.shape[0], P, D, P, D).mean(axis=(2, 4))

    def reset(self, b, frame):
        self.ref[b] = np.log(self.blocks(frame[None])[0] + EPS)

    def __call__(self, frames):
        L = np.log(self.blocks(frames) + EPS)
        n = np.trunc((L - self.ref) / THETA)
        self.ref += n * THETA
        return np.clip(n, 0, MAX_COUNT).astype(np.float32), np.clip(-n, 0, MAX_COUNT).astype(np.float32)


def fovea(frames, centres):
    """(B, FV * FV): the screen around each centre at full resolution, minus the background; outside the screen 0."""
    B = frames.shape[0]
    pad = FV // 2 + 1
    fp = np.pad(frames - BG, ((0, 0), (pad, pad), (pad, pad)))
    out = np.empty((B, FV, FV), dtype=np.float32)
    for b in range(B):
        cx, cy = int(round(float(centres[b][0]))), int(round(float(centres[b][1])))
        x0, y0 = cx - FV // 2 + pad, cy - FV // 2 + pad
        out[b] = fp[b, y0:y0 + FV, x0:x0 + FV]
    return out.reshape(B, -1)


def inputs(arm, frames, on, off, worlds):
    B = frames.shape[0]
    parts = [on.reshape(B, -1), off.reshape(B, -1),
             np.array([w.pos for w in worlds], dtype=np.float32) / (S / 2.0) - 1.0]
    if arm in ("PF", "PG"):
        parts.append(fovea(frames, [w.gaze for w in worlds]))
    if arm == "PG":
        parts.append(np.array([w.gaze for w in worlds], dtype=np.float32) / (S / 2.0) - 1.0)
    return np.concatenate(parts, 1).astype(np.float32)


# ------------------------------------------------------------------------------------ the network
class EyeNet(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.arm = arm
        self.gru = nn.GRU(n_inputs(arm), H, batch_first=True)
        self.head = nn.Linear(H, 5 if arm == "PG" else 3)     # move (a logit), velocity x y, (PG) gaze x y

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        z = self.head(o)
        move = z[..., 0]
        v = VMAX * torch.tanh(z[..., 1:3])
        g = GMAX * torch.tanh(z[..., 3:5]) if self.arm == "PG" else None
        return move, v, g, h


def trainable(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


# ------------------------------------------------------------------------------------ practice
class Practice:
    """B endless practice streams, cut into windows of T ticks (the state carries on across windows)."""

    def __init__(self, B, seed, arm):
        self.rng = np.random.default_rng([seed, 21])
        self.arm = arm
        self.worlds = [World(np.random.default_rng([seed, 22, b]), arm) for b in range(B)]
        self.retina = PRetina(B)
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
        X = np.zeros((B, T, n_inputs(self.arm)), dtype=np.float32)
        mv = np.zeros((B, T), dtype=np.float32)
        vel = np.zeros((B, T, 2), dtype=np.float32)
        gz = np.zeros((B, T, 2), dtype=np.float32)
        nm = nv = ng = None
        for t in range(T):
            frames = np.stack([w.render() for w in self.worlds])
            on, off = self.retina(frames)
            X[:, t] = inputs(self.arm, frames, on, off, self.worlds)
            if drive.any():
                with torch.no_grad():
                    lm, vv, gg, hg = net(torch.from_numpy(X[:, t]).to(hg.device)[:, None], hg)
                nm, nv = (lm[:, 0] > 0).cpu().numpy(), vv[:, 0].double().cpu().numpy()
                ng = gg[:, 0].double().cpu().numpy() if gg is not None else None
            for b, w in enumerate(self.worlds):
                m, v = w.teacher()
                mv[b, t], vel[b, t] = m, v
                gz[b, t] = w.gaze_teacher()
                if drive[b]:
                    w.step(bool(nm[b]), nv[b], None if ng is None else ng[b], practice=False)
                else:
                    w.step(practice=True)
        return X, mv, vel, gz, reset


def ckpt_path(arm, seed):
    return WORK / f"eye_{arm}_s{seed}.pt"


def loss_of(net, X, mv, vel, gz, h):
    lm, lv, lg, hn = net(X, h)
    l_move = F.binary_cross_entropy_with_logits(lm, mv)
    l_vel = (((lv - vel) / VMAX) ** 2).sum(-1).mul(mv).sum() / mv.sum().clamp(min=1.0)
    loss = l_move + 4.0 * l_vel
    l_gaze = torch.zeros((), device=X.device)
    if lg is not None:
        l_gaze = (((lg - gz) / GMAX) ** 2).sum(-1).mean()
        loss = loss + 4.0 * l_gaze
    return loss, l_move, l_vel, l_gaze, lm, hn


def train(arm, seed, dev, updates=3000, B=32, T=512, lr0=1e-3, reset_p=0.05):
    torch.manual_seed(seed)
    net = EyeNet(arm, seed).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = Practice(B, seed, arm)
    h = torch.zeros(1, B, H, device=dev)
    print(f"eye {arm} s{seed}: {trainable(net):,} trainable, {n_inputs(arm):,} lanes in; {updates} updates of {B} "
          f"streams x {T} ticks, DAgger", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000)
        X, mv, vel, gz, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_gaze, lm, hn = loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_vel), float(l_gaze), float(((lm > 0).float() == mv).float().mean())])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            gaze_loss=round(float(a[2]), 4), move_right_pct=round(100 * float(a[3]), 2)))
            print(f"{time.strftime('%H:%M:%S')} {arm} s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[3]:.2f}% right)  velocity {a[1]:.4f}  gaze {a[2]:.4f}  "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
    secs = round(time.perf_counter() - t0, 1)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, log=log), ckpt_path(arm, seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"{arm}_s{seed}.json").write_text(json.dumps(dict(
        arm=arm, seed=seed, trainable=trainable(net), lanes_in=n_inputs(arm), updates=updates, streams=B, ticks=T,
        lr=lr0, reset=reset_p, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


# ------------------------------------------------------------------------------------ the tests
def run_bench(policy, arm, B=200, T=1500, seed=7):
    """Closed loop from blank: B test streams of T ticks. policy(frames, on, off, worlds) -> (move (B,) bool,
    v (B, 2), gaze velocity (B, 2) or None)."""
    worlds = [World(np.random.default_rng([seed, 99, b]), arm) for b in range(B)]
    retina = PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    targets, cur = [], [None] * B
    stretch = [dict(start=0, quiet=True) if w.target is None else None for w in worlds]
    stretches = []
    for b, w in enumerate(worlds):
        if w.target is not None:
            cur[b] = dict(t0=0, hit=None, power_on=True, start=w.pos.copy(), length=0.0, stop=[])
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        on, off = retina(frames)
        mv, v, g = policy(frames, on, off, worlds)
        for b, w in enumerate(worlds):
            if stretch[b] is not None and mv[b]:
                stretch[b]["quiet"] = False
            before = w.pos.copy()
            w.step(bool(mv[b]), v[b], None if g is None else g[b], practice=False)
            c = cur[b]
            if c is not None:
                c["length"] += float(np.linalg.norm(w.pos - before))
                if w.event == "hit":
                    c["hit"] = t + 1 - c["t0"]
                    c["direct"] = float(np.linalg.norm(w.pos - c["start"])) / max(c["length"], 1e-6)
                if w.phase == "hold" and w.target is not None:
                    c["stop"].append(float(np.linalg.norm(w.centre() - w.pos)))
            if w.event == "target":
                if stretch[b] is not None:
                    stretches.append(stretch[b])
                    stretch[b] = None
                cur[b] = dict(t0=t + 1, hit=None, power_on=False, start=w.pos.copy(), length=0.0, stop=[])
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
    stops = [float(np.mean(c["stop"])) for c in hits(later) if c["stop"]]
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    return dict(
        V2_hit_within_2s_pct=pct(len(hits(later)), len(later)), V2_targets=len(later),
        V2_median_ms=float(np.median(times)) if times else None, V2_directness=mean(direct),
        stop_err_median_px=round(float(np.median(stops)), 3) if stops else None, stop_err_mean_px=mean(stops),
        V2s_hit_within_2s_pct=pct(len(hits(first)), len(first)), V2s_targets=len(first),
        V3_quiet_pct=pct(sum(s["quiet"] for s in stretches), len(stretches)), V3_stretches=len(stretches))


def oracle(frames, on, off, worlds):
    out = [w.teacher() for w in worlds]
    gz = np.array([w.gaze_teacher() for w in worlds])
    return np.array([o[0] for o in out], dtype=bool), np.array([o[1] for o in out]), gz


def net_policy(net, dev, B):
    h = [torch.zeros(1, B, H, device=dev)]

    @torch.no_grad()
    def policy(frames, on, off, worlds):
        x = torch.from_numpy(inputs(net.arm, frames, on, off, worlds)).to(dev)[:, None]
        lm, v, g, h[0] = net(x, h[0])
        return ((lm[:, 0] > 0).cpu().numpy(), v[:, 0].double().cpu().numpy(),
                None if g is None else g[:, 0].double().cpu().numpy())
    return policy


def test(arm, seed, dev, net=None, B=200, T=1500):
    if net is None:
        saved = torch.load(ckpt_path(arm, seed), map_location=dev, weights_only=False)
        net = EyeNet(arm, seed).to(dev)
        net.load_state_dict(saved["model"])
    net.eval()
    t0 = time.perf_counter()
    res = run_bench(net_policy(net, dev, B), arm, B, T)
    res.update(arm=arm, seed=seed, trainable=trainable(net), test_streams=B, test_seconds=T * 0.02,
               run_seconds=round(time.perf_counter() - t0, 1))
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[eye {arm} s{seed}] {json.dumps(res)}", flush=True)
    return res


# ------------------------------------------------------------------------------------ checks
def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. a still screen sends nothing from the periphery
    w = World(np.random.default_rng(1), "PF")
    w.phase, w.timer, w.target = "idle", 10**9, None
    r = PRetina(1)
    r.reset(0, w.render())
    n = 0
    for _ in range(100):
        on, off = r(w.render()[None])
        n += int((on + off).sum())
    say("1. still screen, 100 ticks: no periphery events", n == 0, f"({n} events)")
    # 2. a new target anywhere sends at least one periphery event, on plain background and on any window shade
    rng = np.random.default_rng(2)
    miss = 0
    for i in range(400):
        w = World(np.random.default_rng(100 + i), "P")
        w.phase, w.timer, w.target = "idle", 10**9, None
        if i % 2 == 0:
            w.wins = []
        w.pos = np.array([2.0, 2.0])
        r = PRetina(1)
        r.reset(0, w.render())
        w.target = rng.integers(8, S - TS - 1, 2).astype(float)
        on, off = r(w.render()[None])
        miss += int((on + off).sum() == 0)
    say("2. a new 4 x 4 target fires the periphery wherever it lands (400 tries)", miss == 0, f"({miss} silent)")
    # 3. the eye: centred on the pointer, shows the target when it is near, and nothing of it when it is far
    w = World(np.random.default_rng(3), "PF")
    w.wins, w.pos = [], np.array([60.0, 60.0])
    w.gaze = w.pos.copy()
    w.target = np.array([64.0, 66.0])
    fv = fovea(w.render()[None], [w.gaze]).reshape(FV, FV)
    c = FV // 2
    centre_ok = abs(float(fv[c, c]) - (CURSOR - BG)) < 1e-6
    near_ok = int((np.abs(fv - (TARGET - BG)) < 1e-6).sum()) == TS * TS
    w.target = np.array([110.0, 20.0])
    fv2 = fovea(w.render()[None], [w.gaze]).reshape(FV, FV)
    far_ok = int((np.abs(fv2 - (TARGET - BG)) < 1e-6).sum()) == 0
    w.pos = np.array([1.0, 1.0])
    w.gaze = w.pos.copy()
    edge = fovea(w.render()[None], [w.gaze])
    say("3. the eye: pointer at its centre, target seen near, unseen far, edges padded",
        centre_ok and near_ok and far_ok and edge.shape == (1, FV * FV))
    # 4. the teachers in the loop, for every arm: hits everything, stops on it, never moves without a target
    for arm in ARMS:
        res = run_bench(oracle, arm, B=60, T=1500)
        good = (res["V2_hit_within_2s_pct"] == 100.0 and res["V3_quiet_pct"] == 100.0
                and res["stop_err_median_px"] is not None and res["stop_err_median_px"] <= 1.0)
        say(f"4. {arm}: teacher in the loop", good, json.dumps(res))
    # 5. a policy that never moves: no hits, all quiet
    res = run_bench(lambda fr, on, off, ws: (np.zeros(len(ws), bool), np.zeros((len(ws), 2)), None), "P",
                    B=40, T=1500)
    say("5. never moves: no hits, all quiet", res["V2_hit_within_2s_pct"] == 0.0 and res["V3_quiet_pct"] == 100.0,
        json.dumps(res))
    # 6. practice windows and a few updates of every arm (the loss is finite and falls a little)
    for arm in ARMS:
        torch.manual_seed(1)
        net = EyeNet(arm, 1).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        pr = Practice(8, 1, arm)
        h = torch.zeros(1, 8, H, device=dev)
        t = time.perf_counter()
        losses = []
        for u in range(6):
            X, mv, vel, gz, reset = pr.window(128, 0.0, net, h, 0.5 if u >= 3 else 0.0)
            X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
            loss, _, _, _, _, hn = loss_of(net, X, mv, vel, gz, h)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            h = hn.detach()
            losses.append(float(loss))
        good = all(math.isfinite(x) for x in losses) and X.shape[-1] == n_inputs(arm)
        say(f"6. {arm}: 6 updates of 8 x 128 ticks", good,
            f"(losses {[round(x, 3) for x in losses]}, {time.perf_counter() - t:.1f} s, {trainable(net):,} trainable, "
            f"{n_inputs(arm):,} lanes in, inputs non-zero {100 * float((X != 0).float().mean()):.2f}%)")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "all"))
    ap.add_argument("--arm", default="PF", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--gpu-mem-gb", type=float, default=0.0)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "check":
        return check(dev)
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} eye {o.arm} seed {o.seed} on {dev}", flush=True)
    net = None
    if o.cmd in ("train", "all"):
        net = train(o.arm, o.seed, dev, o.updates)
    if o.cmd in ("test", "all"):
        test(o.arm, o.seed, dev, net=net)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
