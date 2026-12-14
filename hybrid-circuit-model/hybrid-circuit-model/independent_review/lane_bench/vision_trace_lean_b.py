"""C3b: C3's lanes with one more small front end, START, for the first ticks of a stroke (14 December 2026).
Marks and predictions, written before this script: pass_marks_c3b_start_front.txt.

Why: c3_diag.py showed that on C3's pixel lanes the hand sets off along the END of the path for 22% of rings, 42% of
squares and 59% of triangles (their paths end a few pixels from where they start), and that none of those strokes
ends properly. With the teacher's direction put in for the first five pen-down ticks, a hand-written controller
goes from 63% to 82% of strokes started and finished.

What changes against C3 (vision_trace_lean.py, imported as it stands):
  START   reads, from the sharp eye on the tick the pen first comes down on a fresh start square, which way the
          stroke sets off. One frame, no memory.
  HOLD    for the first 5 pen-down ticks of a stroke the 'which way' lanes carry START's direction on the first
          tick, and after it WAY's direction whenever that does not point back against the hand's own heading
          (else the heading is kept); the 'path' lane is on and 'end shown' is off for those ticks.
Everything else is C3's. This module points vision_trace_lean's lanes, results folder and network files at C3b's,
so C3's own test and practice, started from here, run on C3b's lanes; c3_diag.py --variant b does the same.

usage (from lane_bench/):
  python -I -B -u vision_trace_lean_b.py fronts              (train START, report its quality)
  python -I -B -u vision_trace_lean_b.py check               (selftest)
  python -I -B -u vision_trace_lean_b.py toy --arm G --seed 1   (CH2's network, never trained on pixels)
  python -I -B -u vision_trace_lean_b.py train --arm LB --seed 1   (practice on pixels, then the test)
  python -I -B -u vision_trace_lean_b.py digest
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

import vision_trace_lean as vt  # noqa: E402  (C3, unchanged)

vd, ve, vc, tt = vt.vd, vt.ve, vt.vc, vt.tt
S, FV = vt.S, vt.FV
OUT = HERE / "results" / "trace_lean_b"
HOLD = 5                                         # pen-down ticks at a stroke's start that START and the hold cover
PRESS_PX = 2.0                                   # practice frames: the hand is anywhere within this of the start
START_UPDATES, START_BATCH = 1500, 256
START = None                                     # the frozen front end in use


# ------------------------------------------------------------------------------------ the front end
class StartFront(nn.Module):
    """From the sharp eye, on the first tick the pen is down on a fresh start square: which way the teacher would
    set off (a unit vector)."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(5000 + seed)
        self.conv = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU())
        self.fc = nn.Linear(16 * (FV // 4) * (FV // 4), 2)

    def forward(self, eye):
        return F.normalize(self.fc(self.conv(eye.reshape(-1, 1, FV, FV)).flatten(1)), dim=1, eps=1e-6)


def start_path(seed):
    return ve.WORK / f"trace_start_front_s{seed}.pt"


def start_frames(rng, n, mix=None):
    """n start frames made directly: a guide placed as V10 places it, the staged display as it is on the first tick
    after the press, the hand anywhere within PRESS_PX of the start. Returns the eye (n, FV * FV), the teacher's
    direction (n, 2) and each frame's shape number."""
    w = vc.StagedWorld(np.random.default_rng(int(rng.integers(1 << 31))))
    E, Y = np.zeros((n, FV * FV), dtype=np.float32), np.zeros((n, 2), dtype=np.float32)
    K = np.zeros(n, dtype=np.int64)
    i = 0
    while i < n:
        k = int(rng.integers(0, len(vd.SHAPES))) if mix is None else int(rng.choice(len(vd.SHAPES), p=mix))
        g = vd.place(rng, vd.SHAPES[k])
        r, a = PRESS_PX * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        pos = np.clip(g.start + r * np.array([math.cos(a), math.sin(a)]), 1.0, S - 2.0)
        w.guide, w.kind, w.phase, w.react, w.pos, w.pen = g, vd.SHAPES[k], "trace", 0, pos, True
        w.ink[:] = False
        w.ink |= vd.raster(vd.seg_samples(pos, pos))
        w.s_prog = g.nearest(pos, 0.0, 6.0)[0]
        m, v, p = w.teacher()
        nv = float(np.linalg.norm(v))
        if not m or nv < 1e-6:
            continue
        E[i] = ve.fovea(w.render()[None], [pos])[0]
        Y[i], K[i] = v / nv, k
        i += 1
    return torch.from_numpy(E), torch.from_numpy(Y), K


def train_start(seed, updates=START_UPDATES, n=START_BATCH, lr=3e-3):
    net = StartFront(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng([seed, 61])
    t0 = time.perf_counter()
    for u in range(updates):
        E, Y, _ = start_frames(rng, n, tt.SHAPE_P)
        loss = (1.0 - (net(E) * Y).sum(1)).mean()
        for g in opt.param_groups:
            g["lr"] = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval(), round(time.perf_counter() - t0, 1)


def start_quality(start, way, n=4000, seed=902):
    """On fresh start frames, every shape equally often: how often START, and WAY, point the right way (cosine above
    0.5 with the teacher's direction), by shape."""
    E, Y, K = start_frames(np.random.default_rng([seed, 62]), n)
    with torch.no_grad():
        cs = (start(E) * Y).sum(1).numpy()
        cw = (way(E)[0] * Y).sum(1).numpy()
    q = dict(frames=n)
    for k, name in enumerate(vd.SHAPES):
        m = K == k
        q[name] = dict(frames=int(m.sum()), start_right_pct=round(100.0 * float((cs[m] > 0.5).mean()), 2),
                       way_right_pct=round(100.0 * float((cw[m] > 0.5).mean()), 2),
                       start_cos_median=round(float(np.median(cs[m])), 3),
                       way_cos_median=round(float(np.median(cw[m])), 3))
    return q


def f_marks(q):
    """Marks F1 and F2 from start_quality's answer."""
    need = dict(line=95.0, arc=95.0, corner=95.0, zigzag=95.0, ring=90.0, square=90.0, triangle=70.0)
    f1 = all(q[k]["start_right_pct"] >= need[k] for k in vd.SHAPES)
    f2 = all(q[k]["start_right_pct"] > q[k]["way_right_pct"] for k in ("ring", "square", "triangle"))
    return f1, f2


# ------------------------------------------------------------------------------------ the lanes
_lanes, _load_fronts = vt.lanes, vt.load_fronts


def lanes(frames, on, off, worlds):
    """C3's 17 lanes, with START and the hold in a stroke's first HOLD pen-down ticks."""
    X = _lanes(frames, on, off, worlds)
    eye = torch.from_numpy(ve.fovea(frames, [w.pos for w in worlds]))
    first = [b for b, w in enumerate(worlds)
             if w.pen and not getattr(w, "b_pen", False) and getattr(w, "b_fresh", False)]
    with torch.no_grad():
        fs = vt.FOVEA.spot(eye)[0].numpy()
        stage = vt.WAY(eye)[4].numpy()
        d0 = START(eye[first]).double().numpy() if first else None
    for j, b in enumerate(first):                               # the pen has just come down on a fresh start square
        worlds[b].b_down, worlds[b].b_head = 0, d0[j]
    for b, w in enumerate(worlds):
        if not w.pen:
            w.b_head = None
        elif getattr(w, "b_head", None) is not None:
            w.b_down += 1
            if w.b_down <= HOLD:
                d = np.array([X[b, 11] - X[b, 12], X[b, 13] - X[b, 14]], dtype=np.float64)
                n = float(np.linalg.norm(d))
                if w.b_down > 1 and X[b, 10] > 0.5 and n > 1e-6 and float(d @ w.b_head) >= 0.0:
                    w.b_head = d / n                            # WAY agrees with the heading: follow it
                X[b, 10] = 1.0
                X[b, 11], X[b, 12], X[b, 13], X[b, 14] = tt._split(w.b_head)
                X[b, 15] = X[b, 16] = 0.0
        w.b_pen = bool(w.pen)
        w.b_fresh = bool(fs[b] > 0.5 and stage[b] <= 0) and not w.pen
    return np.clip(X, 0.0, 1.0)


def load_fronts():
    global START
    _load_fronts()
    START = StartFront(1)
    START.load_state_dict(torch.load(start_path(1), map_location="cpu", weights_only=False)["model"])
    START.eval()


def ckpt(arm, seed):
    return ve.WORK / f"trace_lean_b_{arm}_s{seed}.pt"


# C3's practice, test and digest, pointed at C3b's lanes, files and folder.
vt.lanes, vt.load_fronts, vt.ckpt, vt.OUT = lanes, load_fronts, ckpt, OUT


def fronts():
    """Trains START. WHERE, FOVEA and WAY are C2d's and C3's, trained already."""
    ve.WORK.mkdir(parents=True, exist_ok=True)
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    net, secs = train_start(1)
    torch.save(dict(model=net.state_dict(), seed=1), start_path(1))
    load_fronts()
    q = start_quality(START, vt.WAY)
    f1, f2 = f_marks(q)
    (OUT / "train" / "start_front_s1.json").write_text(json.dumps(dict(
        seed=1, updates=START_UPDATES, frames=START_BATCH, lr=3e-3, press_px=PRESS_PX,
        weights=sum(p.numel() for p in net.parameters()), seconds=secs, quality=q, F1=f1, F2=f2), indent=1))
    print(f"{time.strftime('%H:%M:%S')} start front end s1 ({secs:.0f} s): {json.dumps(q)}  F1 {f1}  F2 {f2}",
          flush=True)


def digest():
    vt.digest()
    p = OUT / "digest.txt"
    L = p.read_text().split("\n")
    L[0] = ("C3b (vision_trace_lean_b.py; pass_marks_c3b_start_front.txt): C3's lanes with the START front end and "
            "the hold, on pixels.")
    q = json.loads((OUT / "train" / "start_front_s1.json").read_text())
    L += ["START on 4,000 fresh start frames, right way % (WAY's on the same frames): "
          + ", ".join(f"{k} {q['quality'][k]['start_right_pct']} ({q['quality'][k]['way_right_pct']})"
                      for k in vd.SHAPES) + f"; F1 {q['F1']}, F2 {q['F2']}", ""]
    p.write_text("\n".join(L))
    print("\n".join(L))


def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    load_fronts()
    q = start_quality(START, vt.WAY)
    f1, f2 = f_marks(q)
    print(f"     1. START on fresh start frames (reported; F1 {f1}, F2 {f2}): {json.dumps(q)}", flush=True)
    # two identical sets of practice streams, the teacher driving both: one read by C3's lanes, one by C3b's
    sa = vt.PixStreams([vt.MixStaged(np.random.default_rng([41, 32, b])) for b in range(16)])
    sb = vt.PixStreams([vt.MixStaged(np.random.default_rng([41, 32, b])) for b in range(16)])
    same, other, held_n, lo, hi = 0, 0, 0, 1.0, 0.0
    for t in range(400):
        fa, fb = (np.stack([w.render() for w in s_.worlds]) for s_ in (sa, sb))
        Xa = _lanes(fa, *sa.retina(fa), sa.worlds)
        Xb = lanes(fb, *sb.retina(fb), sb.worlds)
        lo, hi = min(lo, float(Xb.min())), max(hi, float(Xb.max()))
        for b, w in enumerate(sb.worlds):
            if w.pen and getattr(w, "b_head", None) is not None and w.b_down <= HOLD:
                held_n += 1
            else:
                other += 1
                same += int(np.array_equal(Xa[b], Xb[b]))
        for s_ in (sa, sb):
            for w in s_.worlds:
                w.step(practice=True)
    say("2. C3b's lanes equal C3's outside a stroke's first 5 pen-down ticks, and stay in 0-1:",
        same == other and held_n > 0 and lo >= 0.0 and hi <= 1.0,
        f"({same} of {other} ticks equal; {held_n} ticks in a hold; range {lo:.2f}-{hi:.2f})")
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fronts", "check", "train", "toy", "digest"])
    ap.add_argument("--arm", choices=vt.ARMS)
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
        vt.train(a.arm, a.seed, a.updates)
    vt.test(a.arm, a.seed, toy=(a.cmd == "toy"))


if __name__ == "__main__":
    main()
