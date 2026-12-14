"""C3: the circuit hand traces strokes on pixels, through front-end lanes (14 December 2026).
Marks and predictions, written before any training run of this script: pass_marks_c3_circuit_trace_lanes.txt.

V10c's staged display and V10's bench (vision_draw.py, vision_draw_c.py), as V10c and V10d. The network never gets the
3,075 raw lanes. Three small shared-weight front ends read the pixels and the network (hand_trace_toy.py's, CH2's)
gets CH2's 17 lanes (see lanes()):
  WHERE   V9f's front end on the outer view, with V9f's slot (here also emptied while the pen is down)
  FOVEA   C2d's fovea front end on the sharp eye: is a square in view, and where
  WAY     new, on the sharp eye: is a guide under the pen, which way it runs, how much of the stroke is still to
          trace, is it as good as finished, and is any guide in view (a square with no guide in view is fresh)
Practice: Y8's DAgger recipe as C2d ran it (32 streams x 512 ticks), with V10d's mix of shapes and V10's loss.
Test: V10's bench on the staged display (200 streams of 1,500 ticks, bench seed 7), scored by vision_draw.py.
Processors only. Networks are saved beside the repository, never in it.

usage (from lane_bench/):
  python -I -B -u vision_trace_lean.py fronts
  python -I -B -u vision_trace_lean.py check
  python -I -B -u vision_trace_lean.py train --arm G|L0|LB --seed 1 [--updates 1500]
  python -I -B -u vision_trace_lean.py toy --arm LB --seed 1       (CH2's network, never trained on pixels)
  python -I -B -u vision_trace_lean.py digest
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

import vision_draw as vd  # noqa: E402
_raster = vd.raster
import hand_trace_toy as tt  # noqa: E402  (CH2's networks and lanes; it swaps vision_draw's raster for a blank)
vd.raster = _raster          # this script draws the screen
import vision_draw_c as vc  # noqa: E402  (V10c's staged display: vision_draw's worlds are now staged)
import vision_eye as ve  # noqa: E402
import vision_eye_slot as vs  # noqa: E402  (V9f's front end and slot)
import vision_circuit_lean as vl  # noqa: E402  (C2d's fovea front end)

OUT = HERE / "results" / "trace_lean"
S, FV = ve.S, ve.FV
N_LANES, END_PX, ARMS = tt.N_LANES, tt.END_PX, tt.ARMS
IN_VIEW = FV / 2 - 2.5                          # a start square counts as in view when all of it is in the eye
NEAR_PX = 3.0                                   # "a guide is under the pen": where tracing stopped is this near
SLIP_P = 0.02                                   # front-end practice: the pen slips up for a tick this often
JOLT_P, JOLT_SD = 0.10, 1.5                     # and while tracing the hand is jolted this often, by this many px
DONE_PX = 1.5                                   # with this much path left or less, a stroke is as good as finished
END_SHOWN = 0.95                                # "end shown" when the path left reads under this (7.6 px)
FRONT_UPDATES = 2000
FOVEA = WAY = None                              # the frozen front ends in use


class MixStaged(vc.StagedWorld):
    """The staged display with V10d's practice mix of shapes."""

    def _new_guide(self):
        r = self.rng
        self.kind = vd.SHAPES[int(r.choice(len(vd.SHAPES), p=tt.SHAPE_P))]
        self.guide = vd.place(r, self.kind)
        self.phase, self.react, self.since, self.s_prog = "approach", int(r.integers(10, 16)), 0, 0.0


# ------------------------------------------------------------------------------------ the new front end
class WayFront(nn.Module):
    """V10d's WhichWay, asked a little more. From the sharp eye: which way the teacher would move (a unit vector);
    is a guide, inked or not, under the pen; how much of the stroke is still to trace (0-1 for 0-8 px or more); is
    the stroke as good as finished; and is any guide in view at all (the display's second stage)."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(4000 + seed)
        self.conv = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU())
        self.fc = nn.Linear(16 * (FV // 4) * (FV // 4), 6)

    def forward(self, eye):
        z = self.fc(self.conv(eye.reshape(-1, 1, FV, FV)).flatten(1))
        return F.normalize(z[:, :2], dim=1, eps=1e-6), z[:, 2], torch.sigmoid(z[:, 3]), z[:, 4], z[:, 5]


def front_path(seed):
    return ve.WORK / f"trace_way_front_s{seed}.pt"


def labels(w):
    """What the front ends should say for one canvas: [0] a fresh start square is in view, [1:3] its place from the
    eye's centre pixel; [3] a guide (inked or not) is under the pen; [4:6] the teacher's direction and [6] whether it
    counts; [7] the path still to trace, as 0-1 for 0-8 px or more; [8] the stroke is as good as finished; [9] some
    guide is in view."""
    y = np.zeros(10, dtype=np.float32)
    g = w.guide
    if g is None:
        return y
    c = np.round(w.pos).astype(np.int64)
    if w.phase == "approach":
        d = g.start - c
        if np.abs(d).max() <= IN_VIEW:
            y[0], y[1], y[2] = 1.0, d[0], d[1]
        return y
    x0, y0 = c[0] - FV // 2, c[1] - FV // 2
    y[9] = float(g.mask[max(y0, 0):max(y0 + FV, 0), max(x0, 0):max(x0 + FV, 0)].any())
    if float(np.linalg.norm(g.dense - w.pos, axis=1).min()) <= NEAR_PX:
        y[3] = 1.0
        left = (g.L - w.s_prog) if w.phase == "trace" else 0.0
        y[7], y[8] = min(left, END_PX) / END_PX, float(left <= DONE_PX)
        if w.phase == "trace" and w.pen:
            m, v, p = w.teacher()
            n = float(np.linalg.norm(v))
            if m and n > 1e-6:
                y[4], y[5], y[6] = v[0] / n, v[1] / n, 1.0
    return y


def front_batch(worlds, T, rng):
    """T ticks of practice with the teacher driving, the pen slipping up now and then and the hand jolted off the
    path now and then: the eye, and the answers."""
    B = len(worlds)
    E, Y = np.zeros((T, B, FV * FV), dtype=np.float32), np.zeros((T, B, 10), dtype=np.float32)
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        E[t] = ve.fovea(frames, [w.pos for w in worlds])
        for b, w in enumerate(worlds):
            Y[t, b] = labels(w)
            tracing = w.phase == "trace" and w.pen
            if tracing and rng.random() < JOLT_P:                 # the eye must also read the guide from beside it
                w.pos = np.clip(w.pos + rng.normal(0.0, JOLT_SD, 2), 1.0, S - 2.0)
            if tracing and rng.random() < SLIP_P:
                m, v, p = w.teacher()
                w.step(bool(m), np.asarray(v, dtype=np.float64), False, practice=False)
            else:
                w.step(practice=True)
    return torch.from_numpy(E.reshape(T * B, -1)), torch.from_numpy(Y.reshape(T * B, 10))


def way_loss(way, E, Y):
    d, near, left, done, stage = way(E)
    cos = (d * Y[:, 4:6]).sum(1)
    n_near = Y[:, 3].sum().clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits
    loss = (((1.0 - cos) * Y[:, 6]).sum() / Y[:, 6].sum().clamp(min=1.0)
            + bce(near, Y[:, 3], pos_weight=torch.tensor(3.0)) + bce(stage, Y[:, 9])
            + 4.0 * ((left - Y[:, 7]).abs() * Y[:, 3]).sum() / n_near
            + 2.0 * (bce(done, Y[:, 8], reduction="none") * Y[:, 3]).sum() / n_near)
    return loss, (d, near, left, done, stage, cos)


def train_way(seed, updates=FRONT_UPDATES, B=16, T=128, lr=3e-3):
    way = WayFront(seed)
    opt = torch.optim.Adam(way.parameters(), lr=lr)
    worlds = [MixStaged(np.random.default_rng([seed, 51, b])) for b in range(B)]
    rng = np.random.default_rng([seed, 52])
    t0 = time.perf_counter()
    for u in range(updates):
        E, Y = front_batch(worlds, T, rng)
        loss, _ = way_loss(way, E, Y)
        for g in opt.param_groups:
            g["lr"] = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return way.eval(), round(time.perf_counter() - t0, 1)


def front_quality(way, fovea=None, seed=901, B=32, T=256):
    """On fresh practice streams: how right the front ends are. fovea: C2d's fovea front end, or None to leave the
    fresh-square answers out."""
    worlds = [MixStaged(np.random.default_rng([seed, 53, b])) for b in range(B)]
    E, Y = front_batch(worlds, T, np.random.default_rng([seed, 54]))
    with torch.no_grad():
        _, (d, near, left, done, stage, cos) = way_loss(way, E, Y)
        fs = fovea.spot(E) if fovea is not None else None
    Y, near, left, done, stage = Y.numpy(), near.numpy() > 0, left.numpy(), done.numpy() > 0, stage.numpy() > 0
    yes, on, dm, fin, st = Y[:, 0] > 0.5, Y[:, 3] > 0.5, Y[:, 6] > 0.5, Y[:, 8] > 0.5, Y[:, 9] > 0.5
    pct = lambda m: round(100.0 * float(m.mean()), 2) if m.size else None  # noqa: E731
    med = lambda a, q=50: round(float(np.percentile(a, q)), 3) if a.size else None  # noqa: E731
    lerr = (np.abs(left - Y[:, 7]) * END_PX)[on]
    q = dict(guide_ticks=int(on.sum()), guide_yes_pct=pct(near[on]), guide_no_pct=pct(~near[~on]),
             way_ticks=int(dm.sum()), way_cos_median=med(cos.numpy()[dm]), way_cos_p10=med(cos.numpy()[dm], 10),
             left_err_median_px=med(lerr), left_err_p95_px=med(lerr, 95),
             unfinished_said_pct=pct(~done[on & ~fin]), finished_said_pct=pct(done[on & fin]),
             unfinished_far_said_pct=pct(~done[on & (Y[:, 7] * END_PX > 5.0)]),
             stage_yes_pct=pct(stage[st]), stage_no_pct=pct(~stage[~st]))
    if fs is not None:
        fresh = (fs[0].numpy() > 0.5) & ~stage
        err = np.hypot(fs[1].numpy() - Y[:, 1], fs[2].numpy() - Y[:, 2])[yes & fresh]
        q.update(press_ticks=int(yes.sum()), press_yes_pct=pct(fresh[yes]), press_no_pct=pct(~fresh[~yes]),
                 press_err_median_px=med(err), press_err_p95_px=med(err, 95))
    return q


def load_fronts():
    global FOVEA, WAY
    dev = torch.device("cpu")
    vs.load_front(1, dev)
    FOVEA, WAY = vl.FoveaFront(1), WayFront(1)
    FOVEA.load_state_dict(torch.load(vl.fovea_path(1), map_location=dev, weights_only=False)["model"])
    WAY.load_state_dict(torch.load(front_path(1), map_location=dev, weights_only=False)["model"])
    FOVEA.eval()
    WAY.eval()


def fronts():
    """Trains WAY. The 'where' and fovea front ends are C2d's (vision_circuit_lean.py fronts), trained already."""
    ve.WORK.mkdir(parents=True, exist_ok=True)
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    way, secs = train_way(1)
    torch.save(dict(model=way.state_dict(), seed=1), front_path(1))
    load_fronts()
    q = front_quality(WAY, FOVEA)
    (OUT / "train" / "way_front_s1.json").write_text(json.dumps(dict(
        seed=1, updates=FRONT_UPDATES, streams=16, ticks=128, lr=3e-3, slip_p=SLIP_P, jolt_p=JOLT_P, jolt_sd=JOLT_SD,
        weights=sum(p.numel() for p in way.parameters()), seconds=secs, quality=q), indent=1))
    print(f"{time.strftime('%H:%M:%S')} way front end s1 ({secs:.0f} s): {json.dumps(q)}", flush=True)


# ------------------------------------------------------------------------------------ the lanes, from pixels
def lanes(frames, on, off, worlds):
    """CH2's 17 lanes (hand_trace_toy.py), made from the screen by the front ends and the pet's own pen."""
    B = len(worlds)
    vs.keep_trail(worlds)
    sl = vs.slot_lanes(on, off, worlds).astype(np.float64)        # full, and the offset with 2.0 = the screen
    eye = torch.from_numpy(ve.fovea(frames, [w.pos for w in worlds]))
    with torch.no_grad():
        fs, px, py = FOVEA.spot(eye)
        d, here, left, done, stage = WAY(eye)
    px, py, d, left = px.numpy(), py.numpy(), d.numpy(), left.numpy()
    here, done_now = here.numpy() > 0, done.numpy() > 0
    done = np.zeros(B, dtype=bool)
    for b, w in enumerate(worlds):                                # "finished" must be read on two ticks running
        done[b] = done_now[b] and (w.ticks > 0) and getattr(w, "done_prev", False)
        w.done_prev = bool(done_now[b])
    fresh = (fs.numpy() > 0.5) & (stage.numpy() <= 0)             # a square with no guide in view: not pressed yet
    X = np.zeros((B, N_LANES), dtype=np.float32)
    for b, w in enumerate(worlds):
        x = X[b]
        hx, hy = w.pos[0] / S, w.pos[1] / S
        x[0], x[1], x[2], x[3], x[9] = hx, hy, 1.0 - hx, 1.0 - hy, float(w.pen)
        lf = min(float(left[b]), 0.5 / END_PX) if done[b] else max(float(left[b]), 2.0 / END_PX)
        if w.pen:
            w.slot = None                                         # a press empties the slot
            if here[b]:
                x[10] = 1.0
                x[11], x[12], x[13], x[14] = tt._split(d[b])
                if lf < END_SHOWN:
                    x[15], x[16] = 1.0, lf
        else:
            o = None
            if fresh[b]:                                          # a fresh start square in the sharp eye
                o = np.array([px[b], py[b]]) + (np.round(w.pos) - w.pos)
            elif here[b] and not done[b]:                         # the pen came up in mid-stroke: press here
                o = np.zeros(2)
            elif sl[b, 0] > 0.5:                                  # the slot, from the outer view
                o = sl[b, 1:] * (S / 2.0)
            if o is not None:
                x[4] = 1.0
                x[5], x[6], x[7], x[8] = tt._split(o / S)
    return np.clip(X, 0.0, 1.0)


class PixStreams:
    """B staged canvases with their retinas, and the lanes and teacher's answers for each state."""

    def __init__(self, worlds):
        self.worlds, self.B = worlds, len(worlds)
        self.retina = ve.PRetina(self.B)
        for b, w in enumerate(worlds):
            self.retina.reset(b, w.render())

    def power_on(self, b):
        self.worlds[b].power_on()
        self.retina.reset(b, self.worlds[b].render())

    def observe(self):
        frames = np.stack([w.render() for w in self.worlds])
        on, off = self.retina(frames)
        X = lanes(frames, on, off, self.worlds)
        mv, pn = np.zeros(self.B, dtype=np.float32), np.zeros(self.B, dtype=np.float32)
        vel = np.zeros((self.B, 2), dtype=np.float32)
        for b, w in enumerate(self.worlds):
            mv[b], vel[b], pn[b] = w.teacher()
        return X, mv, vel, pn


# ------------------------------------------------------------------------------------ practice and tests
def collect(st, net, h, T, p_net, reset_p, rng):
    """hand_trace_toy.collect on pixels (a power-on also resets that stream's retina)."""
    B = st.B
    reset = rng.random(B) < reset_p
    drive = rng.random(B) < p_net
    h = h * torch.from_numpy(~reset).float()[None, :, None]
    for b in np.nonzero(reset)[0]:
        st.power_on(b)
    X = np.zeros((B, T, N_LANES), dtype=np.float32)
    mv, pn = np.zeros((B, T), dtype=np.float32), np.zeros((B, T), dtype=np.float32)
    vel = np.zeros((B, T, 2), dtype=np.float32)
    hg, P = h, (net.prepare() if drive.any() else None)
    nm = npn = np.zeros(B, dtype=bool)
    nv = np.zeros((B, 2))
    for t in range(T):
        X[:, t], mv[:, t], vel[:, t], pn[:, t] = st.observe()
        if drive.any():
            with torch.no_grad():
                lmp, vv, hg = net.tick(torch.from_numpy(X[:, t]), hg, P)
            nm, npn, nv = (lmp[:, 0] > 0).numpy(), (lmp[:, 1] > 0).numpy(), vv.double().numpy()
        for b, w in enumerate(st.worlds):
            if drive[b]:
                w.step(bool(nm[b]), nv[b], bool(npn[b]), practice=False)
            else:
                w.step(practice=True)
    return X, mv, vel, pn, h


def ckpt(arm, seed):
    return ve.WORK / f"trace_lean_{arm}_s{seed}.pt"


def train(arm, seed, updates=1500, B=32, T=512, reset_p=0.05, quiet=False, save=True):
    load_fronts()
    torch.manual_seed(seed)
    net = tt.make(arm, seed)
    lr0 = 1e-3 if arm == "G" else 0.02
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    st = PixStreams([MixStaged(np.random.default_rng([seed, 32, b])) for b in range(B)])
    rng = np.random.default_rng([seed, 31])
    h = net.start(B)
    if not quiet:
        print(f"C3 {arm} s{seed}: {net.trainable():,} trainable, {N_LANES} lanes; {updates} updates of {B} streams x "
              f"{T} ticks, DAgger, lr {lr0}", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000)
        X, mv, vel, pn, h = collect(st, net, h, T, p_net, reset_p if u else 1.0, rng)
        X, mv, vel, pn = (torch.from_numpy(a) for a in (X, mv, vel, pn))
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_pen, lmp, hn = tt.loss_of(net, X, mv, vel, pn, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        ok = (lmp.detach() > 0).float()
        recent.append([l_move.item(), l_vel.item(), l_pen.item(), (ok[..., 0] == mv).float().mean().item(),
                       (ok[..., 1] == pn).float().mean().item()])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            pen_loss=round(float(a[2]), 4), move_right_pct=round(100 * float(a[3]), 2),
                            pen_right_pct=round(100 * float(a[4]), 2),
                            s_per_update=round((time.perf_counter() - t0) / (u + 1), 2)))
            if not quiet:
                print(f"{time.strftime('%H:%M:%S')} {arm} s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                      f"({100 * a[3]:.2f}% right)  pen {a[2]:.4f} ({100 * a[4]:.2f}% right)  velocity {a[1]:.4f}  "
                      f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
        if save and ((u + 1) % 500 == 0 or u + 1 == updates):
            ve.WORK.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, update=u + 1, log=log), ckpt(arm, seed))
    secs = round(time.perf_counter() - t0, 1)
    if save:
        (OUT / "train").mkdir(parents=True, exist_ok=True)
        (OUT / "train" / f"{arm}_s{seed}.json").write_text(json.dumps(dict(
            arm=arm, seed=seed, trainable=net.trainable(), lanes=N_LANES, updates=updates, streams=B, ticks=T,
            lr=lr0, seconds=secs, torch=torch.__version__, log=log), indent=1))
        print(f"trained in {secs:.0f} s", flush=True)
    return net, log, secs


def net_policy(net, B):
    h, P = [net.start(B)], net.prepare()

    @torch.no_grad()
    def policy(frames, on, off, worlds):
        lmp, vv, h[0] = net.tick(torch.from_numpy(lanes(frames, on, off, worlds)), h[0], P)
        return (lmp[:, 0] > 0).numpy(), vv.double().numpy(), (lmp[:, 1] > 0).numpy()
    return policy


def hand_policy(B):
    pol = tt.hand_policy(B)
    return lambda frames, on, off, worlds: pol(lanes(frames, on, off, worlds))


def test(arm, seed, toy=False):
    """V10's bench on the staged display. toy: CH2's network for this arm and seed, never trained on pixels."""
    load_fronts()
    net = tt.make(arm, seed)
    path = tt.ckpt(arm, seed) if toy else ckpt(arm, seed)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    net.eval()
    t0 = time.perf_counter()
    res = vd.run_bench(net_policy(net, 200))
    kind = "toy" if toy else "pix"
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"{kind}_{arm}_s{seed}.json").write_text(json.dumps(dict(
        kind=kind, arm=arm, seed=seed, trainable=net.trainable(), test_seconds=round(time.perf_counter() - t0, 1),
        test=res, marks=tt.marks(res)), indent=1))
    print(f"{time.strftime('%H:%M:%S')} [{kind} {arm} s{seed}] "
          f"{json.dumps({k: v for k, v in res.items() if k != 'by_shape'})} marks {json.dumps(tt.marks(res))}",
          flush=True)


def digest():
    f = lambda v, w, n=2: f"{v:{w}.{n}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
    L = ["C3 (vision_trace_lean.py; pass_marks_c3_circuit_trace_lanes.txt): the hand traces strokes on pixels, "
         "through front-end lanes.",
         "V10's bench on the staged display: 200 streams of 1,500 ticks, bench seed 7. pix: trained on pixels. toy: "
         "CH2's network, never trained on pixels.", "",
         f"{'kind':4s} {'arm':3s} {'seed':>4s} {'strokes':>7s} {'started%':>8s} {'coverage':>8s} {'acc px':>7s} "
         f"{'stray':>6s} {'st+fin%':>7s} {'pen up%':>7s} {'still%':>6s} {'D0 D1 D2 D3':>11s} {'shapes':>6s}   "
         f"coverage by shape ({', '.join(vd.SHAPES)})"]
    for p in sorted((OUT / "test").glob("*_s*.json")):
        d = json.loads(p.read_text())
        r, m = d["test"], d["marks"]
        L.append(f"{d['kind']:4s} {d['arm']:3s} {d['seed']:4d} {r['strokes']:7d} {f(r['started_pct'], 8)} "
                 f"{f(r['coverage_median'], 8, 4)} {f(r['accuracy_median_px'], 7, 3)} {f(r['stray_median'], 6, 3)} "
                 f"{f(r['start_and_finish_pct'], 7)} {f(r['quiet_pen_pct'], 7)} {f(r['quiet_move_pct'], 6)} "
                 f"{' '.join('Y ' if m[k] else 'n ' for k in tt.D_MARKS):>11s} "
                 f"{'Y' if m['every_shape'] else 'n':>6s}   "
                 + " ".join(f(r["by_shape"][k]["coverage"], 5, 2) for k in vd.SHAPES))
    (OUT / "digest.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------ selftest
def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    load_fronts()
    q = front_quality(WAY, FOVEA)
    ge = lambda v, x: v is not None and v >= x  # noqa: E731
    le = lambda v, x: v is not None and v <= x  # noqa: E731
    say("1a. a fresh start square, on fresh streams:", ge(q["press_yes_pct"], 97.0) and ge(q["press_no_pct"], 97.0)
        and le(q["press_err_median_px"], 0.5) and le(q["press_err_p95_px"], 1.5), json.dumps(q))
    say("1b. the way front end on fresh streams:", ge(q["guide_yes_pct"], 97.0) and ge(q["guide_no_pct"], 97.0)
        and ge(q["way_cos_median"], 0.97) and le(q["left_err_median_px"], 0.75)
        and ge(q["unfinished_far_said_pct"], 98.0) and ge(q["finished_said_pct"], 90.0))
    st = PixStreams([MixStaged(np.random.default_rng([41, 32, b])) for b in range(16)])
    net = tt.make("LB", 1)
    X, mv, vel, pn, h = collect(st, net, net.start(16), 300, 0.0, 1.0, np.random.default_rng(5))
    say("2. the lanes stay in 0-1:", X.min() >= 0.0 and X.max() <= 1.0,
        f"range {X.min():.2f}-{X.max():.2f}; press point shown on {100 * X[..., 4].mean():.1f}% of ticks, path on "
        f"{100 * X[..., 10].mean():.1f}%, end shown on {100 * X[..., 15].mean():.1f}%; teacher: move "
        f"{100 * mv.mean():.1f}%, pen {100 * pn.mean():.1f}%")
    t0 = time.perf_counter()
    r = vd.run_bench(hand_policy(100), B=100)
    m = tt.marks(r)
    print(f"     3. a hand-written controller on the pixel lanes (100 streams of V10's bench, "
          f"{time.perf_counter() - t0:.0f} s): {json.dumps({k: v for k, v in r.items() if k != 'by_shape'})} marks "
          f"{json.dumps(m)} coverage by shape {json.dumps({k: r['by_shape'][k]['coverage'] for k in vd.SHAPES})}",
          flush=True)
    for arm in ARMS:
        t0 = time.perf_counter()
        train(arm, 1, updates=2, quiet=True, save=False)
        print(f"     4. {arm}: {(time.perf_counter() - t0) / 2:.1f} s an update with the teacher driving", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fronts", "check", "train", "toy", "digest"])
    ap.add_argument("--arm", choices=ARMS)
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
    assert a.arm, "pick --arm"
    if a.cmd == "train":
        train(a.arm, a.seed, a.updates)
    test(a.arm, a.seed, toy=(a.cmd == "toy"))


if __name__ == "__main__":
    main()
