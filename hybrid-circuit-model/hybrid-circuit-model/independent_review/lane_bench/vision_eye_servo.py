"""V9g: the slot with a reach reflex (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9g_slot_reflex.txt.

slot_diag3.py found why V9f's networks find only 28-59% of the targets on screen at power-on although their slot holds
the right place after the wake-up blink in 77-83% of cases: (1) when the slot is on the target the networks set off
the right way (aim cosine 0.74-0.87) but drift (0.46-0.59 by ticks 30-59) and miss 30-67% of them, ending a median
8.5-16.5 px away with the slot still holding the target; (2) in 13-19% of cases the slot is empty after the blink and
the target is then almost never found. Two changes, no training (V9f's networks and front ends as they are):
 1. At a blink the pet knows it has just blinked, so for the 5 ticks after any blink the slot is set when s > 0.5
    (otherwise s > 0.9 as in V9f); the rest of V9f's rule (more than 10 px from the pointer's last 8 positions)
    stands.
 2. "reflex": while the slot is full, the move decision is 'move' and the velocity is the teacher's own rule aimed at
    the slot (0.25 of the way a tick, at most 6 px a tick); when the pointer is within 4 px of the slot the slot
    empties (as in V9f) and the network drives again for the last few pixels. "noreflex": change 1 alone.
Tests: V9f's (W, W2 and N at E50, W at LAT1) on V9's fresh streams, for each network seed and arm.

usage (from lane_bench/):
  python -I -B -u vision_eye_servo.py check
  python -I -B -u vision_eye_servo.py test --arm reflex|noreflex --seed 1
  python -I -B -u vision_eye_servo.py digest
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402
import vision_eye_wakeblink as vw  # noqa: E402
import vision_eye_slot as vs  # noqa: E402

OUT = HERE / "results" / "eye_reflex"
S_BLINK, BLINK_TICKS = 0.5, 5
ARMS = ("reflex", "noreflex")
TESTS = vs.TESTS
BLINKS = {"n": 0, "mask": None}
_blink, _inputs = vw.blink, vs.inputs


def blink_count(retina, frames, which):
    BLINKS["n"] += 1
    BLINKS["mask"] = np.array(which, dtype=bool).copy()
    return _blink(retina, frames, which)


SEEN = {"n": 0}


def count_blinks(worlds):
    """Each stream's ticks since its last blink (a blink call since the last tick counts as a blink now)."""
    fresh = BLINKS["n"] != SEEN["n"]
    SEEN["n"] = BLINKS["n"]
    mask = BLINKS["mask"] if (fresh and BLINKS["mask"] is not None) else np.zeros(len(worlds), dtype=bool)
    for b, w in enumerate(worlds):
        if w.ticks == 0 or not hasattr(w, "since_blink"):
            w.since_blink = 99
        w.since_blink = 0 if mask[b] else w.since_blink + 1


def inputs(arm, frames, on, off, worlds):
    count_blinks(worlds)
    return _inputs(arm, frames, on, off, worlds)


def sets_slot(s, spot, w):
    thr = S_BLINK if getattr(w, "since_blink", 99) <= BLINK_TICKS else vs.S_ON
    return s > thr and vs.trail_px(w, spot) > vs.TRAIL_PX


vw.blink = blink_count
ve.inputs = inputs
vs.sets_slot = sets_slot


def reflex_policy(policy):
    """While the slot is full: move, at the teacher's velocity towards the slot."""

    def pol(frames, on, off, worlds):
        lm, v = policy(frames, on, off, worlds)
        lm, v = lm.copy(), v.copy()
        for b, w in enumerate(worlds):
            if getattr(w, "slot", None) is not None:
                goal = (np.asarray(w.slot, dtype=np.float64) + 1.0) * (ve.S / 2.0)
                d = (goal - w.pos) * ve.GAIN
                sp = float(np.linalg.norm(d))
                if sp > ve.VMAX:
                    d = d * (ve.VMAX / sp)
                lm[b], v[b] = 5.0, d
        return lm, v
    return pol


def test(arm, seed, dev):
    net = vs.load(seed, dev)
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for mode, cond in TESTS:
        t0 = time.perf_counter()
        pol = ev.logit_policy(net, dev, len(streams))
        if arm == "reflex":
            pol = reflex_policy(pol)
        res = vw.run_bench(pol, "PFRg", streams, mode, cond, drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm=arm, net_seed=seed, blink=mode, cond=cond, rule="R0", bench_seeds=list(ev.TEST_SEEDS),
                   streams=len(streams), s_blink=S_BLINK, blink_ticks=BLINK_TICKS,
                   run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"{arm}_s{seed}_{mode}_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [V9g {arm} s{seed} {mode} {cond}] V2s(wake) {res['V2s_wake_pct']} "
              f"({res['V2s_wake_targets']})  V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}  V3 "
              f"{res['V3_quiet_pct']}  ({res['run_seconds']} s)", flush=True)


def digest():
    L = ["V9g, THE SLOT WITH A REACH REFLEX (vision_eye_servo.py; pass_marks_v9g_slot_reflex.txt). V9f's networks and front "
         "ends, no training; the slot set at s > 0.5 for 5 ticks after a blink (else 0.9); reflex = the teacher's rule "
         "towards the slot while it is full. V9's fresh streams, 600 a network. V9f's W E50 numbers: V2s(wake) "
         "37.1 / 59.1 / 28.3%.",
         "arm      net  blink cond | V2s(wake)% | V2%     stop px | V3%"]
    marks = dict(G1=[], G2=[], G3=[], G4=[])
    for arm in ARMS:
        for s in ev.NETS:
            for mode, cond in TESTS:
                f = OUT / "test" / f"{arm}_s{s}_{mode}_{cond}.json"
                x = json.loads(f.read_text()) if f.exists() else None
                if x is None:
                    L.append(f"{arm:8s} {s}    {mode:5s} {cond:5s}| missing")
                else:
                    L.append(f"{arm:8s} {s}    {mode:5s} {cond:5s}| {x['V2s_wake_pct']!s:>9}  | "
                             f"{x['V2_hit_within_2s_pct']!s:>6}  {x['stop_err_median_px']!s:>6}  | {x['V3_quiet_pct']!s:>6}")
                if arm != "reflex":
                    continue
                g = lambda k: (x or {}).get(k)  # noqa: E731
                if (mode, cond) == ("W", "E50"):
                    marks["G1"].append(g("V2s_wake_pct") is not None and g("V2s_wake_pct") >= 80.0)
                    marks["G2"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                       g("stop_err_median_px") is not None and g("stop_err_median_px") <= 1.0)
                    marks["G3"].append(g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
                if (mode, cond) == ("W2", "E50"):
                    marks["G4"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                       g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
    for k, name, pred in (("G1", "G1 (finds what is already there): reflex W E50 V2s(wake) >= 80%", 55),
                          ("G2", "G2 (new targets unharmed): reflex W E50 V2 >= 90% and stop <= 1.0 px", 75),
                          ("G3", "G3 (keeps still): reflex W E50 V3 >= 85%", 50),
                          ("G4", "G4 (blinks while busy do no harm): reflex W2 E50 V2 >= 90% and V3 >= 85%", 35)):
        m = marks[k]
        L.append(f"{name}: {'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} (prediction {pred}%)")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. ticks since a blink: a blink call marks its streams; ticks without a call count up
    class Wd:
        def __init__(self):
            self.ticks, self.pos = 0, np.array([10.0, 10.0])
    ws = [Wd(), Wd()]
    for w in ws:
        w.ticks = 1
    BLINKS["n"], BLINKS["mask"] = BLINKS["n"] + 1, np.array([True, False])
    marks = []
    for t in range(3):
        count_blinks(ws)
        marks.append([w.since_blink for w in ws])
    say("1. a blink sets its streams' count to 0 once; it then counts up", marks == [[0, 100], [1, 101], [2, 102]],
        f"({marks})")
    # 2. the slot rule: s > 0.5 counts within 5 ticks of a blink, else s > 0.9
    w = Wd()
    w.trail = [np.array([10.0, 10.0])]
    w.since_blink = 3
    a = sets_slot(0.6, np.array([60.0, 60.0]), w)
    w.since_blink = 6
    b_ = sets_slot(0.6, np.array([60.0, 60.0]), w)
    c = sets_slot(0.95, np.array([60.0, 60.0]), w)
    d = sets_slot(0.95, np.array([12.0, 10.0]), w)
    say("2. after a blink s > 0.5 sets the slot; later only s > 0.9; never next to the pointer's trail",
        a and not b_ and c and not d, f"({a}, {b_}, {c}, {d})")
    # 3. the reflex: with a full slot it moves at the teacher's velocity towards it; with none it leaves the network be
    w1, w2 = Wd(), Wd()
    w1.slot = np.array([0.0, 0.0])
    w2.slot = None
    pol = reflex_policy(lambda f, on, off, worlds: (np.array([-1.0, -1.0]), np.zeros((2, 2))))
    lm, v = pol(None, None, None, [w1, w2])
    want = (np.array([64.0, 64.0]) - w1.pos) * ve.GAIN
    want = want * min(1.0, ve.VMAX / float(np.linalg.norm(want)))
    say("3. reflex: full slot -> move at the teacher's velocity towards it; empty slot -> the network's own output",
        lm[0] > 0 and np.allclose(v[0], want) and lm[1] < 0 and np.allclose(v[1], 0.0), f"(v {v[0].round(3)} want "
        f"{want.round(3)})")
    # 4. the bench runs with both arms
    net = vs.load(1, dev)
    st = [(9, b) for b in range(8)]
    r1 = vw.run_bench(reflex_policy(ev.logit_policy(net, dev, 8)), "PFRg", st, "W", T=200, drop_seed=5)
    r2 = vw.run_bench(ev.logit_policy(net, dev, 8), "PFRg", st, "W", T=200, drop_seed=5)
    say("4. V9d's bench runs with both arms", True, f"(8 x 200 ticks: reflex V2s(wake) {r1['V2s_wake_pct']} of "
        f"{r1['V2s_wake_targets']}, V2 {r1['V2_hit_within_2s_pct']}; noreflex V2s(wake) {r2['V2s_wake_pct']}, V2 "
        f"{r2['V2_hit_within_2s_pct']})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "test", "digest"))
    ap.add_argument("--arm", choices=ARMS, default="reflex")
    ap.add_argument("--seed", type=int, default=1)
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
    print(f"{time.strftime('%H:%M:%S')} test V9g {o.arm} seed {o.seed} on {dev}", flush=True)
    test(o.arm, o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
