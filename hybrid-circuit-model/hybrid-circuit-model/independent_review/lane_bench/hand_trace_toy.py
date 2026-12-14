"""CH2: the circuit hand traces strokes on clean lanes (14 December 2026).
Marks and predictions, written before this script: pass_marks_ch2_circuit_trace_toy.txt.

V10's canvas logic (vision_draw.py's DrawWorld: shapes, teacher, timings, events), with V10b's one change (the
teacher presses within 1.5 px). Nothing is drawn on a screen and the ink is not kept. The network gets 17 lanes that
front ends on V10c's staged display could give (see lanes()), a little noisy, and answers move, velocity and pen.
Networks: hand_toy.py's (CH1's), that file unchanged, with one more output for the pen.
  G    a GRU on the lanes        L0   the layered circuit, one gate a lane        LB   L0 with receptor banks
Practice: CH1's DAgger recipe with V10's loss. Test: V10's bench (200 streams of 1,500 ticks, bench seed 7), scored
by vision_draw.py's own stroke_metrics and summarize. Processors only. Networks are saved beside the repository.

usage (from lane_bench/):
  python -I -B -u hand_trace_toy.py check
  python -I -B -u hand_trace_toy.py run --arm G|L0|LB --seed 1 [--updates 1500]
  python -I -B -u hand_trace_toy.py digest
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

import hand_toy as ht  # noqa: E402  (CH1's networks)
import layered as ly  # noqa: E402
import vision_draw as vd  # noqa: E402  (V10's canvas, teacher and scoring)

OUT = HERE / "results" / "hand_trace_toy"
WORLD = "TRACE"
ARMS = ("G", "L0", "LB")
S, VMAX = vd.S, vd.VMAX
N_LANES = 17
END_PX = 8.0                                    # "end shown" when this much path or less is left
ANGLE_SD, PRESS_SD, LEFT_SD = math.radians(8.0), 0.3, 0.25     # how far off the lanes are, a tick
SHAPE_P = np.array([0.04 if k == "line" else 0.16 for k in vd.SHAPES])   # V10d's practice mix
B_TRAIN, T_TRAIN, RESET_P = ht.B_TRAIN, ht.T_TRAIN, ht.RESET_P
D_MARKS = ("D0", "D1", "D2", "D3")

vd.STOP = 1.5                                   # V10b's change: the teacher presses within 1.5 px
_BLANK = np.zeros((S, S), dtype=bool)
vd.raster = lambda samples, width=vd.WIDTH: _BLANK  # noqa: E731  (no screen here: no guide mask, no ink)

# ------------------------------------------------------------------------------------ TRACE as a hand_toy world
_lanes_of, _level_lanes = ht.lanes_of, ht.level_lanes
LEVELS = ([0, 1, 2, 3, 11, 12, 13, 14, 16], [5, 6, 7, 8], [0.5 * 2 ** k / S for k in range(ht.KB)])
ht.lanes_of = lambda w: N_LANES if w == WORLD else _lanes_of(w)  # noqa: E731
ht.level_lanes = lambda w: LEVELS if w == WORLD else _level_lanes(w)  # noqa: E731
ht.GRU_H[WORLD] = 176
ht.W_OF[(WORLD, "L0")] = 62


class MixWorld(vd.DrawWorld):
    """V10's canvas with V10d's practice mix of shapes."""

    def _new_guide(self):
        r = self.rng
        self.kind = vd.SHAPES[int(r.choice(len(vd.SHAPES), p=SHAPE_P))]
        self.guide = vd.place(r, self.kind)
        self.phase, self.react, self.since, self.s_prog = "approach", int(r.integers(10, 16)), 0, 0.0


def _split(d):
    return max(d[0], 0.0), max(-d[0], 0.0), max(d[1], 0.0), max(-d[1], 0.0)


class Streams:
    """B canvases and the lanes front ends could give for them."""

    def __init__(self, worlds, noise_seed, exact=False):
        self.worlds, self.B, self.exact = worlds, len(worlds), exact
        self.r = np.random.default_rng(noise_seed)

    def observe(self):
        """(lanes (B, 17), and the teacher's move, velocity and pen for each stream's state)."""
        B, r = self.B, self.r
        X = np.zeros((B, N_LANES), dtype=np.float32)
        mv, pn, vel = np.zeros(B, dtype=np.float32), np.zeros(B, dtype=np.float32), np.zeros((B, 2), dtype=np.float32)
        z = np.zeros((B, 4)) if self.exact else r.normal(0.0, 1.0, (B, 4))
        for b, w in enumerate(self.worlds):
            m, v, p = w.teacher()
            mv[b], vel[b], pn[b] = m, v, p
            x = X[b]
            hx, hy = w.pos[0] / S, w.pos[1] / S
            x[0], x[1], x[2], x[3], x[9] = hx, hy, 1.0 - hx, 1.0 - hy, float(w.pen)
            g = w.guide
            if g is None or w.phase not in ("approach", "trace"):
                continue
            if w.phase == "approach" or not w.pen:           # a press point is shown
                p0 = g.start if w.phase == "approach" else g.at(w.s_prog)[0]
                d = (p0 - w.pos + PRESS_SD * z[b, :2]) / S
                x[4] = 1.0
                x[5], x[6], x[7], x[8] = _split(d)
            else:                                            # the pen is down on a stroke being traced
                x[10] = 1.0
                n = math.hypot(v[0], v[1])
                if m and n > 1e-6:
                    a = ANGLE_SD * z[b, 2]
                    c, s = math.cos(a), math.sin(a)
                    x[11], x[12], x[13], x[14] = _split(((c * v[0] - s * v[1]) / n, (s * v[0] + c * v[1]) / n))
                left = g.L - w.s_prog
                if left <= END_PX:
                    x[15] = 1.0
                    x[16] = min(max((left + LEFT_SD * z[b, 3]) / END_PX, 0.0), 1.0)
        return np.clip(X, 0.0, 1.0), mv, vel, pn


# ------------------------------------------------------------------------------------ the networks
class TraceGRU(ht.ToyGRU):
    """CH1's GRU with a fourth output. Its first answer holds two numbers: move and pen."""

    def __init__(self, seed):
        super().__init__(WORLD, seed)
        self.head = nn.Linear(ht.GRU_H[WORLD], 4)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        z = self.head(o)
        return z[..., [0, 3]], VMAX * torch.tanh(z[..., 1:3]), h


class TraceCircuit(ht.HandCircuit):
    """CH1's circuit with two more output nodes, read as their difference for the pen, as "move" is."""

    def __init__(self, arm, seed):
        super().__init__(WORLD, arm, seed)
        kw = dict(rise_only_first=self.NR, log_cap=True, cap_hi=2.0)
        self.Lout = ly.ConductanceLayer(self.Lout.d_in, 8, 2, seed + 9, torch.device("cpu"), **kw)
        self._scale_init(self.Lout, 22.0 if self.bank else 3.0, torch.Generator().manual_seed(seed * 53 + 11))
        self.STATE = self.NC + sum(self.widths) + 8

    @staticmethod
    def _coeffs(P, width, s_mid, sw=None):                   # hand_toy's tick passes 6 for the output layer
        return ht.HandCircuit._coeffs(P, P[1].shape[-1], s_mid, sw)

    def _read(self, vo):
        beta = self.beta.float()
        both = beta * torch.stack([vo[..., 0] - vo[..., 1], vo[..., 6] - vo[..., 7]], -1)
        return both, VMAX * torch.tanh(beta * (vo[..., 2:4] - vo[..., 4:6]))


def make(arm, seed):
    return TraceGRU(seed) if arm == "G" else TraceCircuit(arm, seed)


def ckpt(arm, seed):
    return vd.WORK / f"trace_toy_{arm}_s{seed}.pt"


# ------------------------------------------------------------------------------------ practice
def collect(st, net, h, T, p_net, reset_p, rng):
    """One window: the network drives a stream with chance p_net; the answers are the teacher's for each state."""
    B = st.B
    reset = rng.random(B) < reset_p
    drive = rng.random(B) < p_net
    h = h * torch.from_numpy(~reset).float()[None, :, None]
    for b in np.nonzero(reset)[0]:
        st.worlds[b].power_on()
    X = np.zeros((B, T, N_LANES), dtype=np.float32)
    mv, pn = np.zeros((B, T), dtype=np.float32), np.zeros((B, T), dtype=np.float32)
    vel = np.zeros((B, T, 2), dtype=np.float32)
    hg, P = h, (net.prepare() if drive.any() else None)
    nm = npn = np.zeros(B, dtype=bool)
    nv = np.zeros((B, 2))
    for t in range(T):
        X[:, t], mv[:, t], vel[:, t], pn[:, t] = st.observe()
        if P is not None or drive.any():
            with torch.no_grad():
                lmp, vv, hg = net.tick(torch.from_numpy(X[:, t]), hg, P)
            nm, npn, nv = (lmp[:, 0] > 0).numpy(), (lmp[:, 1] > 0).numpy(), vv.double().numpy()
        for b, w in enumerate(st.worlds):
            if drive[b]:
                w.step(bool(nm[b]), nv[b], bool(npn[b]), practice=False)
            else:
                w.step(practice=True)
    return X, mv, vel, pn, h


def loss_of(net, X, mv, vel, pn, h):
    lmp, lv, hn = net(X, h)
    l_move = F.binary_cross_entropy_with_logits(lmp[..., 0], mv)
    l_pen = F.binary_cross_entropy_with_logits(lmp[..., 1], pn)
    l_vel = (((lv - vel) / VMAX) ** 2).sum(-1).mul(mv).sum() / mv.sum().clamp(min=1.0)
    return l_move + 4.0 * l_vel + l_pen, l_move, l_vel, l_pen, lmp, hn


def train(arm, seed, updates=1500, B=B_TRAIN, T=T_TRAIN, quiet=False, save=True):
    torch.manual_seed(seed)
    net = make(arm, seed)
    lr0 = 1e-3 if arm == "G" else 0.02
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    st = Streams([MixWorld(np.random.default_rng([seed, 22, b])) for b in range(B)], [seed, 23])
    rng = np.random.default_rng([seed, 21])
    h = net.start(B)
    if not quiet:
        print(f"hand_trace_toy {arm} s{seed}: {net.trainable():,} trainable, {N_LANES} lanes; {updates} updates of "
              f"{B} streams x {T} ticks, DAgger, lr {lr0}", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / (updates / 3.0))
        X, mv, vel, pn, h = collect(st, net, h, T, p_net, RESET_P if u else 1.0, rng)
        X, mv, vel, pn = (torch.from_numpy(a) for a in (X, mv, vel, pn))
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_pen, lmp, hn = loss_of(net, X, mv, vel, pn, h)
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
                            pen_right_pct=round(100 * float(a[4]), 2)))
            if not quiet:
                print(f"{time.strftime('%H:%M:%S')} {arm} s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                      f"({100 * a[3]:.2f}% right)  pen {a[2]:.4f} ({100 * a[4]:.2f}% right)  velocity {a[1]:.4f}  "
                      f"{(time.perf_counter() - t0) / (u + 1):.3f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
    if save:
        vd.WORK.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, updates=updates, log=log), ckpt(arm, seed))
    return net, log, round(time.perf_counter() - t0, 1)


# ------------------------------------------------------------------------------------ the test (V10's bench)
def hand_policy(B):
    """A hand-written controller that sees only the lanes: what they allow (selftest 2)."""
    wait = np.zeros(B, dtype=np.int64)

    def policy(X):
        X = X.astype(np.float64)
        shown, path, end = X[:, 4] > 0.5, X[:, 10] > 0.5, X[:, 15] > 0.5
        wait[:] = np.where(shown | path, wait + 1, 0)
        d = np.stack([X[:, 5] - X[:, 6], X[:, 7] - X[:, 8]], 1) * S
        dist = np.linalg.norm(d, axis=1)
        v = d * vd.GAIN
        v = v * np.minimum(1.0, VMAX / np.maximum(np.linalg.norm(v, axis=1), 1e-9))[:, None]
        go = shown & (wait > 12)
        mv, pen = go & (dist > vd.STOP), go & (dist <= vd.STOP)
        w = np.stack([X[:, 11] - X[:, 12], X[:, 13] - X[:, 14]], 1)
        n = np.linalg.norm(w, axis=1)
        left = X[:, 16] * END_PX
        vt = w / np.maximum(n, 1e-9)[:, None] * np.where(end, np.minimum(vd.DRAW_V, left), vd.DRAW_V)[:, None]
        lift = end & (left <= 1.0)
        mv = np.where(path, ~lift & (n > 0.1), mv)
        pen = np.where(path, ~lift, pen)
        return mv, np.where(path[:, None], vt, v), pen
    return policy


def bench(net=None, B=200, T=1500, seed=7, mode="net"):
    """V10's run_bench without the screen. mode: net, teacher (exact lanes; its own answers drive) or hand."""
    worlds = [vd.DrawWorld(np.random.default_rng([seed, 98, b])) for b in range(B)]
    st = Streams(worlds, [seed, 97], exact=(mode == "teacher"))
    strokes, cur, stretches = [], [None] * B, []
    quiet = [dict(pen=False, move=False) for _ in range(B)]
    cosines, ratios = [], []
    h, P, pol = None, None, None
    if mode == "net":
        h, P = net.start(B), net.prepare()
    elif mode == "hand":
        pol = hand_policy(B)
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
            if X[b, 10] > 0.5 and tm[b] > 0.5 and mv[b]:    # tracing: the aim and speed against the teacher's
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
                    strokes.append(vd.stroke_metrics(cur[b]))
                cur[b] = None
                quiet[b] = dict(pen=False, move=False)
    for b in range(B):
        if cur[b] is not None and cur[b]["lifted_end"]:
            strokes.append(vd.stroke_metrics(cur[b]))
        if quiet[b] is not None:
            stretches.append(quiet[b])
    res = vd.summarize(strokes, stretches)
    res["trace_cos_median"] = round(float(np.median(cosines)), 4) if cosines else None
    res["trace_speed_ratio_median"] = round(float(np.median(ratios)), 4) if ratios else None
    res["trace_ticks"] = len(cosines)
    return res


def marks(res):
    """V10's D0-D3 for one test, and whether every shape's median coverage reaches 0.90."""
    ge = lambda v, x: v is not None and v >= x  # noqa: E731
    le = lambda v, x: v is not None and v <= x  # noqa: E731
    cov = [res["by_shape"][k]["coverage"] for k in vd.SHAPES]
    return dict(D0=ge(res["started_pct"], 90.0),
                D1=ge(res["coverage_median"], 0.90) and le(res["accuracy_median_px"], 1.0),
                D2=le(res["stray_median"], 0.05) and ge(res["quiet_pen_pct"], 95.0),
                D3=ge(res["start_and_finish_pct"], 90.0),
                every_shape=all(ge(c, 0.90) for c in cov))


def _level(g, c):
    """Mark L for one seed: a circuit's test c against the GRU's g."""
    keys = ("started_pct", "start_and_finish_pct", "coverage_median", "accuracy_median_px")
    if any(g[k] is None or c[k] is None for k in keys):
        return False
    return (g["started_pct"] - c["started_pct"] <= 5.0
            and g["start_and_finish_pct"] - c["start_and_finish_pct"] <= 5.0
            and g["coverage_median"] - c["coverage_median"] <= 0.05
            and c["accuracy_median_px"] - g["accuracy_median_px"] <= 0.2)


def run(arm, seed, updates):
    net, log, secs = train(arm, seed, updates)
    net.eval()
    t0 = time.perf_counter()
    res = bench(net)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if updates == 1500 else f"_u{updates}"
    path = OUT / f"{arm}_s{seed}{tag}.json"
    path.write_text(json.dumps(dict(arm=arm, seed=seed, trainable=net.trainable(), lanes=N_LANES, updates=updates,
                                    streams=B_TRAIN, ticks=T_TRAIN, seconds=secs,
                                    test_seconds=round(time.perf_counter() - t0, 1), torch=torch.__version__,
                                    test=res, marks=marks(res), log=log), indent=1))
    print(f"trained in {secs:.0f} s; test: {json.dumps({k: v for k, v in res.items() if k != 'by_shape'})}\n"
          f"marks: {json.dumps(marks(res))}\nwrote {path.name}", flush=True)


def digest():
    f = lambda v, w, n=2: f"{v:{w}.{n}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
    L = ["CH2 (hand_trace_toy.py; pass_marks_ch2_circuit_trace_toy.txt): the circuit hand traces strokes on clean "
         "lanes.", "V10's bench without the screen: 200 streams of 1,500 ticks, bench seed 7.", "",
         f"{'arm':3s} {'seed':>4s} {'updates':>7s} {'trainable':>9s} {'strokes':>7s} {'started%':>8s} "
         f"{'coverage':>8s} {'acc px':>7s} {'stray':>6s} {'st+fin%':>7s} {'pen up%':>7s} {'still%':>6s} "
         f"{'aim cos':>7s} {'speed':>6s} {'D0 D1 D2 D3':>11s} {'shapes':>6s}"]
    got = {}
    for p in sorted(OUT.glob("*_s*.json")):
        d = json.loads(p.read_text())
        r, m = d["test"], d["marks"]
        if d["updates"] == 1500:
            got[(d["arm"], d["seed"])] = d
        L.append(f"{d['arm']:3s} {d['seed']:4d} {d['updates']:7d} {d['trainable']:9,d} {r['strokes']:7d} "
                 f"{f(r['started_pct'], 8)} {f(r['coverage_median'], 8, 4)} {f(r['accuracy_median_px'], 7, 3)} "
                 f"{f(r['stray_median'], 6, 3)} {f(r['start_and_finish_pct'], 7)} {f(r['quiet_pen_pct'], 7)} "
                 f"{f(r['quiet_move_pct'], 6)} {f(r['trace_cos_median'], 7, 3)} "
                 f"{f(r['trace_speed_ratio_median'], 6, 3)} "
                 f"{' '.join('Y ' if m[k] else 'n ' for k in D_MARKS):>11s} {'Y' if m['every_shape'] else 'n':>6s}")
    L += ["", "Median coverage by shape (" + ", ".join(vd.SHAPES) + "):"]
    for (arm, seed), d in sorted(got.items()):
        L.append(f"  {arm:3s} s{seed}: " + "  ".join(f(d["test"]["by_shape"][k]["coverage"], 6, 3)
                                                   for k in vd.SHAPES)
                 + "   started and finished %: " + "  ".join(f(d["test"]["by_shape"][k]["start_finish_pct"], 6, 1)
                                                               for k in vd.SHAPES))
    seeds = (1, 2, 3)
    if all((a, s) in got for a in ARMS for s in seeds):
        ok = lambda a, k: [bool(got[(a, s)]["marks"][k]) for s in seeds]  # noqa: E731
        T_ = lambda a, k: [got[(a, s)]["test"][k] for s in seeds]  # noqa: E731
        allm = lambda a: [all(got[(a, s)]["marks"][k] for k in D_MARKS) for s in seeds]  # noqa: E731
        L += ["", "MARKS (each on every one of seeds 1-3)"]
        L.append(f"  V   G passes D0 and D1: {'PASS' if all(ok('G', 'D0')) and all(ok('G', 'D1')) else 'FAIL'} "
                 f"D0 {ok('G', 'D0')} D1 {ok('G', 'D1')}")
        for a in ARMS:
            L.append(f"  {a:3s} D0 {ok(a, 'D0')}  D1 {ok(a, 'D1')}  D2 {ok(a, 'D2')}  D3 {ok(a, 'D3')}  all four "
                     f"{allm(a)}  every shape {ok(a, 'every_shape')}")
        c_arms = [a for a in ("L0", "LB") if all(allm(a))]
        L.append(f"  C   one circuit arm passes D0-D3: {'PASS (' + ', '.join(c_arms) + ')' if c_arms else 'FAIL'}")
        e_arms = [a for a in c_arms if all(ok(a, "every_shape"))]
        L.append("  E   every shape at 0.90 for that arm: "
                 + ("PASS (" + ", ".join(e_arms) + ")" if e_arms else "FAIL"))
        lv = {a: [_level(got[("G", s)]["test"], got[(a, s)]["test"]) for s in seeds] for a in ("L0", "LB")}
        best = max(("L0", "LB"), key=lambda a: sum(v or 0.0 for v in T_(a, "start_and_finish_pct")))  # NOTE 1
        L.append(f"  L   the better circuit arm ({best}) level with G: {'PASS' if all(lv[best]) else 'FAIL'} "
                 f"{lv[best]}  (L0 {lv['L0']}, LB {lv['LB']})")
    (OUT / "digest.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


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
    say("2. a hand-written controller on the noisy lanes passes D0-D3:", all(m[k] for k in D_MARKS),
        brief(r) + " " + json.dumps(m) + " coverage by shape " + json.dumps({k: r["by_shape"][k]["coverage"]
                                                                              for k in vd.SHAPES}))
    st = Streams([MixWorld(np.random.default_rng([41, 22, b])) for b in range(32)], [41, 23])
    net = make("LB", 1)
    X, mv, vel, pn, h = collect(st, net, net.start(32), 400, 0.0, 1.0, np.random.default_rng(5))
    say("3. the lanes stay in 0-1:", X.min() >= 0.0 and X.max() <= 1.0,
        f"range {X.min():.2f}-{X.max():.2f}; press point shown on {100 * X[..., 4].mean():.1f}% of ticks, path on "
        f"{100 * X[..., 10].mean():.1f}%, end shown on {100 * X[..., 15].mean():.1f}%; teacher: move "
        f"{100 * mv.mean():.1f}%, pen {100 * pn.mean():.1f}%")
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
        train(arm, 1, updates=2, quiet=True, save=False)
        print(f"     5. {arm}: {(time.perf_counter() - t0) / 2:.2f} s an update with the teacher driving", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "digest"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    if a.cmd == "digest":
        return digest()
    assert a.arm, "pick --arm"
    run(a.arm, a.seed, a.updates)


if __name__ == "__main__":
    main()
