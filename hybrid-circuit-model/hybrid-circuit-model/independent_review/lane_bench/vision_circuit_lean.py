"""C2d: the circuit pointer on front-end lanes (14 December 2026).
Marks and predictions, written before any run of this script's training: pass_marks_c2d_circuit_pointer_lanes.txt.

Y8's screen, practice and bench (vision_eye.py), as C2b and C2c. The network no longer gets the 3,074 raw lanes. Two
small shared-weight front ends read the pixels, and the network (hand_toy.py's, CH1's) gets what they say, as lanes:
  WHERE   V9f's front end on the outer view (vision_eye_slot.py's, trained as V9f trained it, then frozen)
  FOVEA   a new front end of the same shape on the sharp eye: is a target in view, and where from the pointer
Two worlds, the pixel versions of CH1's:
  PIX     V9f's slot, by V9f's rule: hand (4 levels), "full", the slot's offset (4 levels), "seen", the eye's
          offset (4 levels). 14 lanes. Arms G, L0, LB.
  PIXF    no slot. CH1's FLASH lanes made from pixels: hand, the WHERE map as 16 lanes for x and 16 for y (left out
          when it points within 10 px of the pointer's own trail, as the slot's rule does), "seen", the eye's offset,
          and "gone" (3 ticks after "seen" goes out). 42 lanes. Arms G, LB, LBH.
Practice: Y8's DAgger recipe for C2c's 1,500 updates of 32 streams x 512 ticks. Tests: V9's fresh streams on time
(E50, 600 streams) and Y8's bench (seed 7), as C2c. Processors only. Networks are saved beside the repository, never
in it.

usage (from lane_bench/):
  python -I -B -u vision_circuit_lean.py fronts
  python -I -B -u vision_circuit_lean.py check
  python -I -B -u vision_circuit_lean.py train --world PIX|PIXF --arm G|L0|LB|LBH --seed 1 [--updates 1500]
  python -I -B -u vision_circuit_lean.py test --world PIX --arm LB --seed 1
  python -I -B -u vision_circuit_lean.py digest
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
import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402
import vision_eye_slot as vs  # noqa: E402  (V9f's front end and slot; keeps the pointer's trail)

OUT = HERE / "results" / "circuit_lean"
ARM = "PFL"
S, P, FV, FOV = ve.S, ve.P, ve.FV, 16.0
P2, KX = P * P, ht.KX
WORLDS = ("PIX", "PIXF")
ARMS = {"PIX": ("G", "L0", "LB"), "PIXF": ("G", "LB", "LBH")}
N_LANES = {"PIX": 14, "PIXF": ht.lanes_of("FLASH")}
NET_WORLD = {"PIX": "PIX", "PIXF": "FLASH"}        # the hand_toy world whose networks each world uses
GONE_T = 3
IN_VIEW = FV / 2 - 2.5                              # a target counts as in view when its whole square is in the eye
FOVEA_UPDATES = 1000
FOVEA = None                                        # the frozen fovea front end in use
WORLD = "PIX"                                       # which lanes inputs() builds

# ------------------------------------------------------------------------------------ PIX as a hand_toy world
_lanes_of, _level_lanes = ht.lanes_of, ht.level_lanes
PIX_LEVELS = ([0, 1, 2, 3], [5, 6, 7, 8, 10, 11, 12, 13], [0.5 * 2 ** k / S for k in range(ht.KB)])
ht.lanes_of = lambda w: N_LANES["PIX"] if w == "PIX" else _lanes_of(w)  # noqa: E731
ht.level_lanes = lambda w: PIX_LEVELS if w == "PIX" else _level_lanes(w)  # noqa: E731
ht.GRU_H["PIX"] = 178
ht.W_OF[("PIX", "L0")] = 62


# ------------------------------------------------------------------------------------ the fovea front end
class FoveaFront(nn.Module):
    """V9e's front end, on the sharp eye. Two scores a pixel: one says where the target is (its place is their
    weighted centre), the other whether one is in view at all (taken over all pixels against a threshold)."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(2000 + seed)
        self.conv = nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(), nn.Conv2d(12, 12, 3, padding=1),
                                  nn.ReLU(), nn.Conv2d(12, 2, 1))
        self.gain = nn.Parameter(torch.tensor(5.0))                  # 'in view' = sigmoid(gain x best score - bias),
        self.bias = nn.Parameter(torch.tensor(2.0))                  # which starts near 0.15
        g = torch.arange(FV, dtype=torch.float32) - FV // 2          # a pixel's offset from the eye's centre pixel
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("gx", gx.reshape(-1), persistent=False)
        self.register_buffer("gy", gy.reshape(-1), persistent=False)

    def spot(self, img):
        """img (N, FV * FV), the eye's lanes -> (s, x, y): the chance a target is in view, its offset in pixels."""
        z = self.conv(img.reshape(-1, 1, FV, FV)).reshape(-1, 2, FV * FV)
        p = torch.softmax(z[:, 0], -1)
        s = torch.sigmoid(self.gain * z[:, 1].amax(-1) - self.bias)
        return s, (p * self.gx).sum(-1), (p * self.gy).sum(-1)


def fovea_path(seed):
    return ve.WORK / f"lean_fovea_s{seed}.pt"


def eye_truth(w):
    """(in view, the target centre's offset from the eye's centre pixel) for one world."""
    if w.target is None:
        return False, np.zeros(2)
    d = w.centre() - np.round(w.gaze)
    return bool(np.abs(d).max() <= IN_VIEW), d


def fovea_batch(worlds, T):
    """T ticks of Y8's practice, teacher driving: the eye's lanes and the truth for each."""
    B = len(worlds)
    X, Y, D = (np.zeros((B, T, FV * FV), dtype=np.float32), np.zeros((B, T), dtype=np.float32),
               np.zeros((B, T, 2), dtype=np.float32))
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        X[:, t] = ve.fovea(frames, [w.gaze for w in worlds])
        for b, w in enumerate(worlds):
            Y[b, t], D[b, t] = eye_truth(w)
            w.step(practice=True)
    return X.reshape(B * T, -1), Y.reshape(-1), D.reshape(B * T, 2)


def fovea_loss(front, X, Y, D):
    s, x, y = front.spot(torch.from_numpy(X))
    yt, dt = torch.from_numpy(Y), torch.from_numpy(D)
    s = s.clamp(1e-6, 1.0 - 1e-6)
    bce = -(yt * torch.log(s) + (1.0 - yt) * torch.log(1.0 - s)).mean()
    err = torch.sqrt((x - dt[:, 0]) ** 2 + (y - dt[:, 1]) ** 2 + 1e-4)  # in pixels
    return 4.0 * bce + (err * yt).sum() / yt.sum().clamp(min=1.0), s, x, y


def train_fovea(seed, updates=FOVEA_UPDATES, B=16, T=128, lr=3e-3):
    front = FoveaFront(seed)
    opt = torch.optim.Adam(front.parameters(), lr=lr)
    worlds = [ve.World(np.random.default_rng([seed, 31, b]), "PF") for b in range(B)]
    t0 = time.perf_counter()
    for u in range(updates):
        X, Y, D = fovea_batch(worlds, T)
        for g in opt.param_groups:
            g["lr"] = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, _, _, _ = fovea_loss(front, X, Y, D)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return front.eval(), round(time.perf_counter() - t0, 1)


def fovea_quality(front, seed=900, B=32, T=256):
    """On fresh practice streams: how well the front end says 'in view', and how far off its place is."""
    worlds = [ve.World(np.random.default_rng([seed, 32, b]), "PF") for b in range(B)]
    X, Y, D = fovea_batch(worlds, T)
    with torch.no_grad():
        s, x, y = front.spot(torch.from_numpy(X))
    s, x, y = s.numpy(), x.numpy(), y.numpy()
    yes = Y > 0.5
    err = np.hypot(x - D[:, 0], y - D[:, 1])[yes & (s > 0.5)]
    if not len(err):
        err = np.array([float("inf")])
    return dict(in_view_ticks=int(yes.sum()), said_yes_pct=round(100.0 * float((s[yes] > 0.5).mean()), 2),
                no_view_ticks=int((~yes).sum()), said_no_pct=round(100.0 * float((s[~yes] <= 0.5).mean()), 2),
                err_median_px=round(float(np.median(err)), 3), err_p95_px=round(float(np.percentile(err, 95)), 3))


def load_fronts():
    global FOVEA
    dev = torch.device("cpu")
    vs.load_front(1, dev)
    f = FoveaFront(1)
    f.load_state_dict(torch.load(fovea_path(1), map_location=dev, weights_only=False)["model"])
    FOVEA = f.eval()


def fronts():
    dev = torch.device("cpu")
    ve.WORK.mkdir(parents=True, exist_ok=True)
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    if not vs.front_path(1).exists():
        vs.OUT = OUT                                               # its training record goes with this run's
        vs.front(1, dev)
    f, secs = train_fovea(1)
    q = fovea_quality(f)
    torch.save(dict(model=f.state_dict(), seed=1, quality=q), fovea_path(1))
    (OUT / "train" / "fovea_front_s1.json").write_text(json.dumps(dict(
        seed=1, updates=FOVEA_UPDATES, streams=16, ticks=128, lr=3e-3,
        weights=sum(p.numel() for p in f.parameters()),
        seconds=secs, quality=q), indent=1))
    print(f"{time.strftime('%H:%M:%S')} fovea front end s1 ({secs:.0f} s): {json.dumps(q)}", flush=True)


# ------------------------------------------------------------------------------------ the lanes
def _where(on, off, worlds):
    """V9f's front end on the outer view: (s, the place in pixels, block chances (B, P, P)); s is 0 with no pulses."""
    maps = torch.from_numpy(np.stack([on, off], 1).astype(np.float32))
    with torch.no_grad():
        p = torch.softmax(vs.FRONT.logits(maps), -1)[:, :P2]
        s = p.sum(-1)
        x = (p * vs.FRONT.gx).sum(-1) / s.clamp(min=1e-9)
        y = (p * vs.FRONT.gy).sum(-1) / s.clamp(min=1e-9)
    quiet = (on + off).reshape(len(worlds), -1).sum(1) <= 0
    s = np.where(quiet, 0.0, s.numpy())
    return s, x.numpy(), y.numpy(), p.numpy().reshape(-1, P, P) * (~quiet)[:, None, None]


def lean_lanes(frames, on, off, worlds):
    B = len(worlds)
    vs.keep_trail(worlds)
    pos = np.array([w.pos for w in worlds], dtype=np.float64)
    h = pos / S
    hand = np.stack([h[:, 0], h[:, 1], 1.0 - h[:, 0], 1.0 - h[:, 1]], 1)
    eye = ve.fovea(frames, [w.gaze for w in worlds])
    with torch.no_grad():
        s, fx, fy = FOVEA.spot(torch.from_numpy(eye))
    s = s.numpy().astype(np.float64)
    gaze = np.array([np.round(w.gaze) for w in worlds], dtype=np.float64)
    d_eye = np.stack([fx.numpy(), fy.numpy()], 1) + (gaze - pos)       # from the pointer itself, not the eye's centre
    seen = s > 0.5
    if WORLD == "PIX":
        sl = vs.slot_lanes(on, off, worlds).astype(np.float64)        # full, and the offset with 2.0 = the screen
        X = np.concatenate([hand, sl[:, :1], ht.split(sl[:, 1:] / 2.0), s[:, None],
                            ht.split(d_eye / S) * seen[:, None]], 1)
    else:
        sw, x, y, p = _where(on, off, worlds)
        wx, wy = np.zeros((B, KX)), np.zeros((B, KX))
        gone = np.zeros(B)
        for b, w in enumerate(worlds):
            if w.ticks == 0 or not hasattr(w, "gone_t"):
                w.gone_t, w.was_seen = 0, False
            if sw[b] > 0 and vs.trail_px(w, vs.spot_px(x[b], y[b])) > vs.TRAIL_PX:
                wx[b] = p[b].sum(0).reshape(KX, -1).sum(1)
                wy[b] = p[b].sum(1).reshape(KX, -1).sum(1)
            if w.was_seen and not seen[b]:
                w.gone_t = GONE_T
            gone[b] = float(w.gone_t > 0)
            w.gone_t, w.was_seen = max(w.gone_t - 1, 0), bool(seen[b])
        X = np.concatenate([hand, wx, wy, s[:, None], ht.split(d_eye / FOV) * seen[:, None], gone[:, None]], 1)
    return np.clip(X, 0.0, 1.0).astype(np.float32)


_n_inputs, _inputs = ve.n_inputs, ve.inputs


def n_inputs(arm):
    return N_LANES[WORLD] if arm == ARM else _n_inputs(arm)


def inputs(arm, frames, on, off, worlds):
    if arm == ARM:
        return lean_lanes(frames, on, off, worlds)
    return _inputs(arm, frames, on, off, worlds)


ve.n_inputs, ve.inputs = n_inputs, inputs


# ------------------------------------------------------------------------------------ networks, practice, tests
def make(world, arm, seed):
    return ht.make(NET_WORLD[world], arm, seed)


class Stepper:
    """The network as Y8's practice calls it: one tick at a time."""

    def __init__(self, net):
        self.net, self.P = net, net.prepare()

    @torch.no_grad()
    def __call__(self, x, h):
        m, v, hn = self.net.tick(x[:, 0], h, self.P)
        return m[:, None], v[:, None], None, hn


def ckpt(world, arm, seed):
    return ve.WORK / f"lean_{world}_{arm}_s{seed}.pt"


def train(world, arm, seed, updates=1500, B=32, T=512, reset_p=0.05, quiet=False, save=True):
    global WORLD
    WORLD = world
    load_fronts()
    torch.manual_seed(seed)
    net = make(world, arm, seed)
    lr0 = 1e-3 if arm == "G" else 0.02
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = ve.Practice(B, seed, ARM)
    h = net.start(B)
    if not quiet:
        print(f"C2d {world} {arm} s{seed}: {net.trainable():,} trainable, {N_LANES[world]} lanes; {updates} updates "
              f"of {B} streams x {T} ticks, DAgger, lr {lr0}", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000)
        X, mv, vel, gz, reset = pr.window(T, reset_p if u else 1.0, Stepper(net), h, p_net)
        X, mv, vel = torch.from_numpy(X), torch.from_numpy(mv), torch.from_numpy(vel)
        h = h * torch.from_numpy(~reset).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, lm, hn = ht.loss_of(net, X, mv, vel, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        recent.append([l_move.item(), l_vel.item(), ((lm.detach() > 0).float() == mv).float().mean().item()])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            move_right_pct=round(100 * float(a[2]), 2),
                            s_per_update=round((time.perf_counter() - t0) / (u + 1), 2)))
            if not quiet:
                print(f"{time.strftime('%H:%M:%S')} {world} {arm} s{seed} update {u + 1:5d}/{updates}  move "
                      f"{a[0]:.4f} ({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  "
                      f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
        if save and ((u + 1) % 500 == 0 or u + 1 == updates):
            ve.WORK.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model=net.state_dict(), world=world, arm=arm, seed=seed, update=u + 1, log=log),
                       ckpt(world, arm, seed))
    secs = round(time.perf_counter() - t0, 1)
    if save:
        (OUT / "train").mkdir(parents=True, exist_ok=True)
        (OUT / "train" / f"{world}_{arm}_s{seed}.json").write_text(json.dumps(dict(
            world=world, arm=arm, seed=seed, trainable=net.trainable(), lanes=N_LANES[world], updates=updates,
            streams=B, ticks=T, lr=lr0, seconds=secs, torch=torch.__version__, log=log), indent=1))
        print(f"trained in {secs:.0f} s", flush=True)
    return net, log, secs


def net_policy(net, B):
    h, P = [net.start(B)], net.prepare()

    @torch.no_grad()
    def policy(frames, on, off, worlds):
        m, v, h[0] = net.tick(torch.from_numpy(ve.inputs(ARM, frames, on, off, worlds)), h[0], P)
        return m.double().numpy(), v.double().numpy()
    return policy


def lanes_policy(B):
    """A hand-written controller that sees only PIX's lanes: go where the eye says if it sees a target, else where
    the slot says; wait 12 ticks after the first of them lights. It shows what these lanes allow."""
    wait = np.zeros(B, dtype=np.int64)

    def policy(frames, on, off, worlds):
        x = ve.inputs(ARM, frames, on, off, worlds).astype(np.float64)
        seen, full = x[:, 9] > 0.5, x[:, 4] > 0.5
        d_eye = np.stack([x[:, 10] - x[:, 11], x[:, 12] - x[:, 13]], 1) * S
        d_slot = np.stack([x[:, 5] - x[:, 6], x[:, 7] - x[:, 8]], 1) * S
        d = np.where(seen[:, None], d_eye, d_slot)
        any_ = seen | full
        wait[:] = np.where(any_, wait + 1, 0)
        v = d * ve.GAIN
        sp = np.linalg.norm(v, axis=1)
        v = v * np.minimum(1.0, ve.VMAX / np.maximum(sp, 1e-9))[:, None]
        go = any_ & (wait > 12) & ((np.linalg.norm(d, axis=1) > ve.STOP) | ~seen)
        return np.where(go, 1.0, -1.0), v
    return policy


def bench_both(policy_of, seed):
    """V9's fresh streams on time (600 streams) and Y8's bench (seed 7), as C2c's test."""
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    t0 = time.perf_counter()
    e50 = ev.bench(policy_of(len(streams)), ARM, streams, "R0", "E50", drop_seed=1000 * seed + ev.TEST_SEEDS[0])
    e50.update(bench_seeds=list(ev.TEST_SEEDS), streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
    s7 = [(7, b) for b in range(200)]
    y8 = ev.bench(policy_of(len(s7)), ARM, s7, "R0", "E50")
    y8.update(bench_seeds=[7], streams=200)
    return e50, y8


def test(world, arm, seed):
    global WORLD
    WORLD = world
    load_fronts()
    net = make(world, arm, seed)
    net.load_state_dict(torch.load(ckpt(world, arm, seed), map_location="cpu", weights_only=False)["model"])
    net.eval()
    e50, y8 = bench_both(lambda B: net_policy(net, B), seed)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for tag, res in (("E50", e50), ("seed7", y8)):
        res.update(world=world, arm=arm, net_seed=seed)
        (OUT / "test" / f"{world}_{arm}_s{seed}_{tag}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [{world} {arm} s{seed} {tag}] "
              f"{json.dumps({k: res[k] for k in ev.STD_KEYS})}", flush=True)


def digest():
    L = ["C2d (vision_circuit_lean.py; pass_marks_c2d_circuit_pointer_lanes.txt): the circuit pointer on front-end "
         "lanes.", "V2: new targets reached within 2 s. Stop: median stop error, px. V3: quiet stretches kept.", "",
         f"{'world':5s} {'arm':4s} {'seed':>4s} {'test':6s} {'V2 %':>7s} {'targets':>7s} {'stop px':>8s} "
         f"{'V3 %':>7s} {'reach ms':>8s} {'at power-on %':>13s}"]
    f = lambda v, w, n=2: f"{v:{w}.{n}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
    for p in sorted((OUT / "test").glob("*.json")):
        d = json.loads(p.read_text())
        tag = p.stem.split("_")[-1]
        L.append(f"{d.get('world', '-'):5s} {d.get('arm', '-'):4s} {d.get('net_seed', 0):4d} {tag:6s} "
                 f"{f(d['V2_hit_within_2s_pct'], 7)} {d['V2_targets']:7d} {f(d['stop_err_median_px'], 8, 3)} "
                 f"{f(d['V3_quiet_pct'], 7)} {f(d['V2_median_ms'], 8, 0)} {f(d['V2s_hit_within_2s_pct'], 13)}")
    (OUT / "digest.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------ selftest
def check():
    global WORLD
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    load_fronts()
    # 1. the fovea front end on fresh streams
    q = fovea_quality(FOVEA)
    say("1. the fovea front end on fresh streams:", q["said_yes_pct"] >= 98.0 and q["said_no_pct"] >= 98.0
        and q["err_median_px"] <= 0.5 and q["err_p95_px"] <= 1.0, json.dumps(q))
    # 2. the lanes stay in 0-1, and PIXF's 'where' lanes point at the slot's place when V9f's rule sets the slot
    for world in WORLDS:
        WORLD = world
        pr = ve.Practice(16, 41, ARM)
        X, mv, vel, gz, reset = pr.window(256, 1.0)
        note = f"range {X.min():.2f}-{X.max():.2f}; mean lanes lit {float((X > 0.05).sum(-1).mean()):.1f}"
        good = X.min() >= 0.0 and X.max() <= 1.0
        if world == "PIX":
            note += (f"; full on {100 * X[..., 4].mean():.1f}% of ticks, seen on "
                     f"{100 * (X[..., 9] > 0.5).mean():.1f}%")
        else:
            lit = X[..., 4:4 + 2 * KX].sum(-1) > 0.5
            note += (f"; 'where' lit on {100 * lit.mean():.2f}% of ticks, gone on {100 * X[..., -1].mean():.2f}%, "
                     f"seen on {100 * (X[..., 4 + 2 * KX] > 0.5).mean():.1f}%")
            good = good and lit.any()
        say(f"2. {world} lanes:", good, note)
    # 3. what PIX's lanes allow: a hand-written controller on them, on Y8's bench
    WORLD = "PIX"
    s7 = [(7, b) for b in range(100)]
    r = ev.bench(lanes_policy(len(s7)), ARM, s7, "R0", "E50")
    print(f"     3. a hand-written controller on PIX's lanes (100 streams of Y8's bench): "
          f"{json.dumps({k: r[k] for k in ev.STD_KEYS})}", flush=True)
    # 4. trainable counts, and a window in one pass against tick by tick
    for world in WORLDS:
        n = {arm: make(world, arm, 1).trainable() for arm in ARMS[world]}
        say(f"4. {world} trainable counts within 10%:", max(n.values()) <= 1.1 * min(n.values()), f"{n}")
    WORLD = "PIX"
    net = make("PIX", "LB", 1)
    pr = ve.Practice(4, 43, ARM)
    X = torch.from_numpy(pr.window(40, 1.0)[0])
    with torch.no_grad():
        m1, v1, h1 = net(X)
        P_, h = net.prepare(), net.start(4)
        ms = []
        for t in range(40):
            m, v, h = net.tick(X[:, t], h, P_)
            ms.append(m)
        d = float((torch.stack(ms, 1) - m1).abs().max())
    say("4. PIX LB: one pass equals tick by tick:", d < 1e-4, f"(max diff {d:.1e})")
    # 5. seconds an update (the networks are thrown away)
    for world in WORLDS:
        for arm in ARMS[world]:
            t0 = time.perf_counter()
            train(world, arm, 1, updates=2, quiet=True, save=False)
            print(f"     5. {world} {arm}: {(time.perf_counter() - t0) / 2:.1f} s an update with the teacher driving",
                  flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fronts", "check", "train", "test", "digest"])
    ap.add_argument("--world", choices=WORLDS)
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == "fronts":
        return fronts()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    if a.cmd == "digest":
        return digest()
    assert a.world and a.arm in ARMS[a.world], "pick --world and one of its arms"
    if a.cmd == "train":
        train(a.world, a.arm, a.seed, a.updates)
    test(a.world, a.arm, a.seed)


if __name__ == "__main__":
    main()
