"""C3c: C3b's lanes with WAY replaced by WAY2, the same front end practised on its own mistakes (14 December 2026).
Marks and predictions, written before this script: pass_marks_c3c_way_on_own_mistakes.txt.

Why: with the first direction of a stroke put right, CH2's hand-written controller still loses strokes at sharp
turns (c3_diag.py's what-if runs: 82% started and finished, against 96% with every direction true). WAY was practised
only on states the teacher reaches. A controller that follows WAY's own readings reaches other states, and there WAY
was never told the answer.

What changes against C3b (vision_trace_lean_b.py, imported as it stands, which imports C3's vision_trace_lean.py as
it stands): WAY2 starts from WAY's weights and is practised for 1,500 more updates in which a stream is driven for a
whole window either by the teacher (WAY's own practice, slips and jolts included) or, with a chance rising to 0.7, by
CH2's hand-written controller reading C3b's lanes as made with the WAY2 being trained. The answers are C3's labels
throughout. Everything else is C3b's. No controller is trained here.

usage (from lane_bench/):
  python -I -B -u vision_trace_lean_c.py fronts              (practise WAY2, report its quality)
  python -I -B -u vision_trace_lean_c.py check               (selftest)
  python -I -B -u vision_trace_lean_c.py toy --arm G --seed 1   (CH2's network, never trained on pixels)
  python -I -B -u vision_trace_lean_c.py train --arm LB --seed 1   (practice on pixels, then the test)
  python -I -B -u vision_trace_lean_c.py digest
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_trace_lean_b as vb  # noqa: E402  (C3b, unchanged; it points vision_trace_lean at C3b's lanes)

vt = vb.vt
vd, ve, tt = vt.vd, vt.ve, vt.tt
S, FV = vt.S, vt.FV
OUT = HERE / "results" / "trace_lean_c"
WAY2_UPDATES, P_CTRL, P_RAMP = 1500, 0.7, 1000


def way2_path(seed):
    return ve.WORK / f"trace_way2_front_s{seed}.pt"


def practice_batch(worlds, retina, pol, T, rng, ctrl):
    """T ticks of practice for the front end: the eye and C3's answers at every tick. Streams with ctrl[b] are driven
    by the hand-written controller on C3b's lanes, made with vt.WAY as it is now; the others by the teacher, with the
    pen slipping up and the hand jolted as in vision_trace_lean.front_batch."""
    B = len(worlds)
    E, Y = np.zeros((T, B, FV * FV), dtype=np.float32), np.zeros((T, B, 10), dtype=np.float32)
    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        E[t] = ve.fovea(frames, [w.pos for w in worlds])
        mv, v, pen = pol(vt.lanes(frames, *retina(frames), worlds))
        for b, w in enumerate(worlds):
            Y[t, b] = vt.labels(w)
            if ctrl[b]:
                w.step(bool(mv[b]), np.asarray(v[b], dtype=np.float64), bool(pen[b]), practice=False)
                continue
            tracing = w.phase == "trace" and w.pen
            if tracing and rng.random() < vt.JOLT_P:
                w.pos = np.clip(w.pos + rng.normal(0.0, vt.JOLT_SD, 2), 1.0, S - 2.0)
            if tracing and rng.random() < vt.SLIP_P:
                m, tv, p = w.teacher()
                w.step(bool(m), np.asarray(tv, dtype=np.float64), False, practice=False)
            else:
                w.step(practice=True)
    return torch.from_numpy(E.reshape(T * B, -1)), torch.from_numpy(Y.reshape(T * B, 10))


def train_way2(seed, updates=WAY2_UPDATES, B=16, T=128, lr=1e-3, quiet=True):
    vb.load_fronts()                                            # 'where', fovea, WAY and START, all frozen
    way2 = vt.WayFront(seed)
    way2.load_state_dict(vt.WAY.state_dict())
    vt.WAY = way2                                               # the lanes are made with the WAY2 being trained
    opt = torch.optim.Adam(way2.parameters(), lr=lr)
    worlds = [vt.MixStaged(np.random.default_rng([seed, 71, b])) for b in range(B)]
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    pol = tt.hand_policy(B)
    rng = np.random.default_rng([seed, 72])
    t0 = time.perf_counter()
    for u in range(updates):
        ctrl = rng.random(B) < P_CTRL * min(1.0, u / P_RAMP)
        E, Y = practice_batch(worlds, retina, pol, T, rng, ctrl)
        loss, _ = vt.way_loss(way2, E, Y)
        for g in opt.param_groups:
            g["lr"] = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if not quiet and (u + 1) % 100 == 0:
            print(f"{time.strftime('%H:%M:%S')} way2 update {u + 1}/{updates} loss {loss.item():.4f} "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
    return way2.eval(), round(time.perf_counter() - t0, 1)


def w1(q):
    """Mark W1 from vision_trace_lean.front_quality's answer: C3's selftest 1b as its NOTE 1 left it."""
    ge = lambda v, x: v is not None and v >= x  # noqa: E731
    return (ge(q["guide_yes_pct"], 97.0) and ge(q["guide_no_pct"], 97.0) and ge(q["way_cos_median"], 0.97)
            and q["left_err_median_px"] is not None and q["left_err_median_px"] <= 0.75
            and ge(q["unfinished_far_said_pct"], 98.0) and ge(q["finished_said_pct"], 90.0))


def load_fronts():
    vb.load_fronts()
    way2 = vt.WayFront(1)
    way2.load_state_dict(torch.load(way2_path(1), map_location="cpu", weights_only=False)["model"])
    vt.WAY = way2.eval()


def ckpt(arm, seed):
    return ve.WORK / f"trace_lean_c_{arm}_s{seed}.pt"


# C3's practice, test and digest, on C3c's lanes, files and folder.
vt.load_fronts, vt.ckpt, vt.OUT = load_fronts, ckpt, OUT


def fronts():
    ve.WORK.mkdir(parents=True, exist_ok=True)
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    way2, secs = train_way2(1, quiet=False)
    torch.save(dict(model=way2.state_dict(), seed=1), way2_path(1))
    load_fronts()
    q = vt.front_quality(vt.WAY, vt.FOVEA)
    (OUT / "train" / "way2_front_s1.json").write_text(json.dumps(dict(
        seed=1, updates=WAY2_UPDATES, streams=16, ticks=128, lr=1e-3, p_ctrl=P_CTRL, p_ramp=P_RAMP, seconds=secs,
        quality=q, W1=w1(q)), indent=1))
    print(f"{time.strftime('%H:%M:%S')} way2 front end s1 ({secs:.0f} s): {json.dumps(q)}  W1 {w1(q)}", flush=True)


def digest():
    vt.digest()
    p = OUT / "digest.txt"
    L = p.read_text().split("\n")
    L[0] = ("C3c (vision_trace_lean_c.py; pass_marks_c3c_way_on_own_mistakes.txt): C3b's lanes with WAY2 for WAY, on "
            "pixels.")
    q = json.loads((OUT / "train" / "way2_front_s1.json").read_text())
    L += [f"WAY2 on fresh teacher-driven streams (W1 {q['W1']}): {json.dumps(q['quality'])}", ""]
    p.write_text("\n".join(L))
    print("\n".join(L))


def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    load_fronts()
    q2 = vt.front_quality(vt.WAY, vt.FOVEA)
    old = vt.WayFront(1)
    old.load_state_dict(torch.load(vt.front_path(1), map_location="cpu", weights_only=False)["model"])
    q1 = vt.front_quality(old.eval(), vt.FOVEA)
    print(f"     1. WAY2 on fresh teacher-driven streams (reported; W1 {w1(q2)}): {json.dumps(q2)}\n"
          f"        WAY on the same streams: {json.dumps(q1)}", flush=True)
    st = vt.PixStreams([vt.MixStaged(np.random.default_rng([41, 32, b])) for b in range(16)])
    lo, hi = 1.0, 0.0
    for t in range(400):
        X, mv, vel, pn = st.observe()
        lo, hi = min(lo, float(X.min())), max(hi, float(X.max()))
        for w in st.worlds:
            w.step(practice=True)
    say("2. the lanes stay in 0-1:", lo >= 0.0 and hi <= 1.0, f"(range {lo:.2f}-{hi:.2f})")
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
