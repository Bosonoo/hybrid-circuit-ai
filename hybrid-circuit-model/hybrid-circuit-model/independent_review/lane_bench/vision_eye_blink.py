"""V9b: a blink, so that the event eye sees what is already on screen (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9b_blink.txt (7:47 am).

A blink sets the periphery's memory of the screen to the plain background, so on the next tick everything that differs
from the background fires, as if it had just appeared. No training: V9r's networks (eye_PFR_s1..3.pt) as they are, on
V9's fresh streams at E50 (on time, 50 frames a second), through V9r's bench.
  B0  a blink at power-on only (the periphery starts from the plain background instead of the first screen)
  B2  a blink at power-on and then every 100 ticks (2 s), whatever the pet is doing

usage (from lane_bench/):
  python -I -B -u vision_eye_blink.py check
  python -I -B -u vision_eye_blink.py test --seed 1 --blink B0
  python -I -B -u vision_eye_blink.py digest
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
import vision_eye_rates as vr  # noqa: E402  (adds the PFR arm to vision_eye; V9r's bench)

OUT = HERE / "results" / "eye_blink"
BLINKS = {"B0": 0, "B2": 100}
_PRetina = ve.PRetina
BG_LOG = float(np.log(ve.BG + ve.EPS))
KEYS = tuple(ev.STD_KEYS) + ("V2s_hit_within_2s_pct", "V2s_targets", "V3_quiet_pct", "V3_stretches", "broken")


def blink_retina(every, power_on=True):
    """vision_eye.PRetina with blinks: at power-on (reset) and, if every > 0, before ticks every, 2 * every, ..."""

    class BlinkRetina(_PRetina):
        made = []

        def __init__(self, B):
            super().__init__(B)
            self.t = 0
            self.blinks = []
            BlinkRetina.made.append(self)

        def reset(self, b, frame):
            if power_on:
                self.ref[b] = BG_LOG
            else:
                super().reset(b, frame)

        def __call__(self, frames):
            if every and self.t > 0 and self.t % every == 0:
                self.ref[:] = BG_LOG
                self.blinks.append(self.t)
            self.t += 1
            return super().__call__(frames)

    return BlinkRetina


def run(policy, arm, streams, blink, T=ev.T_BENCH, drop_seed=0, cond="E50", retina=None):
    """V9r's bench with the periphery swapped for one that blinks (blink None: V9r's bench as it is)."""
    ve.PRetina = retina if retina is not None else (blink_retina(BLINKS[blink]) if blink else _PRetina)
    try:
        return vr.bench_r(policy, arm, streams, "R0", cond, T=T, drop_seed=drop_seed)
    finally:
        ve.PRetina = _PRetina


def load_pfr(seed, dev):
    saved = torch.load(ve.ckpt_path("PFR", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFR", seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    return net


def test(seed, blink, dev):
    net = load_pfr(seed, dev)
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    t0 = time.perf_counter()
    res = run(ev.logit_policy(net, dev, len(streams)), "PFR", streams, blink,
              drop_seed=1000 * seed + ev.TEST_SEEDS[0])
    res.update(arm="PFR", net_seed=seed, blink=blink, every_ticks=BLINKS[blink], rule="R0", cond="E50",
               bench_seeds=list(ev.TEST_SEEDS), streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"PFR_s{seed}_{blink}.json").write_text(json.dumps(res, indent=1))
    print(f"{time.strftime('%H:%M:%S')} [PFR s{seed} {blink}] V2s {res['V2s_hit_within_2s_pct']} "
          f"({res['V2s_targets']} targets)  V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}  "
          f"V3 {res['V3_quiet_pct']}  ({res['run_seconds']} s)", flush=True)


def digest():
    L = ["V9b, A BLINK SO THE EVENT EYE SEES WHAT IS ALREADY THERE (vision_eye_blink.py; pass_marks_v9b_blink.txt).",
         "V9r's networks (PFR s1-s3) unchanged. V9's fresh streams (bench seeds 9-11, 600 a network), E50, move read as "
         "trained (R0). B0 = a blink at power-on; B2 = also every 2 s. 'none' = V9r's test of the same networks.",
         "net  blink | V2s%    (targets) | V2%     stop px  ms     | V3%    (stretches, broken)"]
    marks = dict(K1=[], K2=[], K3=[])
    for s in ev.NETS:
        for blink in ("none", "B0", "B2"):
            f = (vr.OUT / "test" / f"PFR_s{s}_R0_E50.json") if blink == "none" else (
                OUT / "test" / f"PFR_s{s}_{blink}.json")
            if not f.exists():
                L.append(f"{s}    {blink:5s} | missing")
                if blink == "B0":
                    for k in marks:
                        marks[k].append(False)
                continue
            x = json.loads(f.read_text())
            L.append(f"{s}    {blink:5s} | {x['V2s_hit_within_2s_pct']!s:>6}  ({x['V2s_targets']:3d})     | "
                     f"{x['V2_hit_within_2s_pct']!s:>6}  {x['stop_err_median_px']!s:>6}   {x['V2_median_ms']!s:>6} | "
                     f"{x['V3_quiet_pct']!s:>6} ({x['V3_stretches']}, {x['broken']})")
            if blink == "B0":
                v2s, v2, st, v3 = (x["V2s_hit_within_2s_pct"], x["V2_hit_within_2s_pct"], x["stop_err_median_px"],
                                   x["V3_quiet_pct"])
                marks["K1"].append(v2s is not None and v2s >= 80.0)
                marks["K2"].append(v2 is not None and v2 >= 90.0 and st is not None and st <= 1.0)
                marks["K3"].append(v3 is not None and v3 >= 85.0)
    for k, name, p in (("K1", "K1 (finds what is already there): B0 V2s >= 80%", 35),
                       ("K2", "K2 (new targets unharmed): B0 V2 >= 90% and stop <= 1.0 px", 90),
                       ("K3", "K3 (keeps still): B0 V3 >= 85%", 55)):
        m = marks[k]
        L.append(f"{name}: {'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} (prediction {p}%)")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


def _masks(w):
    """(target pixels, window or pointer pixels) of a world's screen, as boolean S x S masks."""
    tm = np.zeros((ve.S, ve.S), dtype=bool)
    ax, ay = int(w.target[0]), int(w.target[1])
    tm[ay:ay + ve.TS, ax:ax + ve.TS] = True
    om = np.zeros((ve.S, ve.S), dtype=bool)
    for x0, y0, ww, hh, _ in w.wins:
        om[y0:y0 + hh, x0:x0 + ww] = True
    cx, cy = int(round(w.pos[0])), int(round(w.pos[1]))
    om[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = True
    return tm, om


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    net = load_pfr(1, dev)
    st = [(9, b) for b in range(20)]
    # 1. blink switched off = V9r's bench
    a = run(ev.logit_policy(net, dev, 20), "PFR", st, None, T=300, drop_seed=5)
    b = run(ev.logit_policy(net, dev, 20), "PFR", st, None, T=300, drop_seed=5,
            retina=blink_retina(0, power_on=False))
    say("1. blink switched off: the same numbers as V9r's bench (PFR s1, 20 streams x 300 ticks)",
        all(a[k] == b[k] for k in KEYS), json.dumps({k: (a[k], b[k]) for k in KEYS}))
    # 2. a blink shows a target that is already there exactly as if it had just appeared
    screens = blocks = bad = plain = fired = anyp = 0
    i = 0
    while screens < 200:
        w = ve.World(np.random.default_rng([7, 31, i]), "PFR")
        i += 1
        if w.target is None:
            continue
        screens += 1
        frame = w.render()
        r1 = _PRetina(1)
        r1.ref[0] = BG_LOG
        on1, off1 = r1(frame[None])
        keep = w.target
        w.target = None
        before = w.render()
        w.target = keep
        r2 = _PRetina(1)
        r2.reset(0, before)
        on2, off2 = r2(frame[None])
        tm, om = _masks(w)
        tb = _PRetina.blocks(tm[None].astype(np.float32))[0] > 0
        ob = _PRetina.blocks(om[None].astype(np.float32))[0] > 0
        free = tb & ~ob
        blocks += int(free.sum())
        bad += int((on1[0][free] != on2[0][free]).sum() + (off1[0][free] != off2[0][free]).sum())
        anyp += int((on1[0][tb] + off1[0][tb]).sum() > 0)
        if not (tb & ob).any():                        # every block of the target on the plain background
            plain += 1
            fired += int(off1[0][tb].sum() > 0)
    say("2. a blink: a target already there fires as if it had just appeared", bad == 0 and fired == plain > 0,
        f"({screens} screens, {blocks} blocks compared, {bad} different; {fired} of the {plain} targets on the plain "
        f"background fire off pulses; {anyp} of all {screens} targets fire some pulse)")
    # 3. B2 blinks at 100, 200, ... only; and B0 / B2 run (numbers reported, not marked)
    for blink, T in (("B2", 450), ("B0", 300)):
        R = blink_retina(BLINKS[blink])
        res = run(ev.logit_policy(net, dev, 20), "PFR", st, blink, T=T, drop_seed=5, retina=R)
        made = R.made[-1]
        want = list(range(100, T, 100)) if BLINKS[blink] else []
        say(f"3. {blink}: blinks at {want} and nowhere else", made.blinks == want and made.t == T,
            f"(blinked at {made.blinks}; V2s {res['V2s_hit_within_2s_pct']} of {res['V2s_targets']}, "
            f"V2 {res['V2_hit_within_2s_pct']}, V3 {res['V3_quiet_pct']})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "test", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blink", choices=tuple(BLINKS), default="B0")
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
    print(f"{time.strftime('%H:%M:%S')} test PFR seed {o.seed} blink {o.blink} on {dev}", flush=True)
    test(o.seed, o.blink, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
