"""After V9f's tests: when the slot holds the target, does the network go there? (13 December 2026, a diagnosis.)
For each PFRg network, V9f's own W E50 test is run again (wake-up blink at tick 25, V9's fresh streams, bench seeds
9-11, 600 streams, the same drop seed), once as trained and once with the three slot lanes fed to the network as zero
(the slot is still kept, so its state can be recorded). For every target on screen at power-on it records the slot 8
ticks after the blink (on the target / elsewhere / empty), whether the target was hit within 100 ticks of the blink,
and in four windows after the blink (ticks 0-9, 10-29, 30-59, 60-99, while the target is still there) how often the
network moved and how well its velocity pointed at the target. This splits a miss into "no slot", "slot but no move"
and "moved the wrong way".

usage (from lane_bench/): python -I -B -u slot_diag3.py --seed 1 --variant slot|noslot
                          python -I -B -u slot_diag3.py summary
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

OUT = HERE / "results" / "eye_slot" / "diag3b"
WINDOWS = ((0, 10), (10, 30), (30, 60), (60, 100))
BLINK = vw.WAKE_TEST
LOOK = BLINK + vs.LATE


def tracked(policy, B):
    rec = [None] * B

    def pol(frames, on, off, worlds):
        lm, v = policy(frames, on, off, worlds)
        for b, w in enumerate(worlds):
            t = int(w.ticks)
            if t == 0:
                rec[b] = None if w.target is None else dict(target=w.target.copy(), open=True, hit=None, slot="empty",
                                                            ticks=[0] * 4, moves=[0] * 4, cos=[0.0] * 4, ncos=[0] * 4,
                                                            min_d=1e9, cleared=None, d_clear=None, end_slot=None)
            r = rec[b]
            if r is None or not r["open"]:
                continue
            if w.event == "hit":
                r["hit"], r["open"] = t, False
                continue
            if w.target is None or not np.array_equal(w.target, r["target"]) or t > BLINK + 100:
                r["open"] = False
                r["end_slot"] = "empty" if w.slot is None else "full"
                continue
            dist = float(np.linalg.norm(w.centre() - w.pos))
            r["min_d"] = min(r["min_d"], dist)
            if t > LOOK and r["slot"] != "empty" and r["cleared"] is None and w.slot is None:
                r["cleared"], r["d_clear"] = t, dist
            if t == LOOK:
                if w.slot is None:
                    r["slot"] = "empty"
                else:
                    sp = (np.asarray(w.slot) + 1.0) * (ve.S / 2.0)
                    r["slot"] = "on" if float(np.linalg.norm(sp - w.centre())) <= vs.NEAR_PX else "elsewhere"
            if t >= BLINK:
                age = t - BLINK
                for wi, (a0, a1) in enumerate(WINDOWS):
                    if a0 <= age < a1:
                        r["ticks"][wi] += 1
                        if lm[b] > 0:
                            r["moves"][wi] += 1
                            d = w.centre() - w.pos
                            sp_, dn = float(np.linalg.norm(v[b])), float(np.linalg.norm(d))
                            if sp_ > 1e-9 and dn > 1e-9:
                                r["cos"][wi] += float(np.dot(v[b], d)) / (sp_ * dn)
                                r["ncos"][wi] += 1
        return lm, v
    return pol, rec


def run(seed, variant, dev):
    net = vs.load(seed, dev)
    if variant == "noslot":
        real = vs.slot_lanes

        def zero_slot(on, off, worlds):
            real(on, off, worlds)
            return np.zeros((len(worlds), 3), dtype=np.float32)
        vs.slot_lanes = zero_slot
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    pol, rec = tracked(ev.logit_policy(net, dev, len(streams)), len(streams))
    t0 = time.perf_counter()
    res = vw.run_bench(pol, "PFRg", streams, "W", "E50", drop_seed=1000 * seed + ev.TEST_SEEDS[0])
    targets = []
    for r in rec:
        if r is not None:
            r = dict(r)
            r.pop("target")
            targets.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"PFRg_s{seed}_{variant}.json").write_text(json.dumps(dict(
        seed=seed, variant=variant, bench=res, targets=targets, seconds=round(time.perf_counter() - t0, 1))))
    print(f"{time.strftime('%H:%M:%S')} PFRg s{seed} {variant}: V2s(wake) {res['V2s_wake_pct']} ({res['V2s_wake_targets']})"
          f"  V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}  V3 {res['V3_quiet_pct']}", flush=True)


def summary():
    L = ["V9f DIAGNOSIS (slot_diag3.py): targets on screen at power-on, W E50 (wake-up blink at tick 25), V9's fresh "
         "streams. 'slot' = as trained; 'noslot' = the slot lanes fed as zero. Slot state 8 ticks after the blink; hit = "
         "within 100 ticks of the blink."]
    for seed in ev.NETS:
        for variant in ("slot", "noslot"):
            f = OUT / f"PFRg_s{seed}_{variant}.json"
            if not f.exists():
                L.append(f"seed {seed} {variant}: missing")
                continue
            d = json.loads(f.read_text())
            ts = d["targets"]
            hit = lambda c: c["hit"] is not None and c["hit"] <= BLINK + 100  # noqa: E731
            L.append(f"seed {seed} {variant}: {len(ts)} power-on targets; hit {sum(map(hit, ts))} "
                     f"({100 * sum(map(hit, ts)) / max(len(ts), 1):.1f}%; the bench says {d['bench']['V2s_wake_pct']}%)")
            for state in ("on", "elsewhere", "empty"):
                g = [c for c in ts if c["slot"] == state]
                if not g:
                    continue
                parts = []
                for wi, (a0, a1) in enumerate(WINDOWS):
                    tk = sum(c["ticks"][wi] for c in g)
                    mv = sum(c["moves"][wi] for c in g)
                    nc = sum(c["ncos"][wi] for c in g)
                    cs = sum(c["cos"][wi] for c in g)
                    parts.append(f"{a0}-{a1 - 1}: moving {100 * mv / max(tk, 1):.0f}%, cos {cs / max(nc, 1):.2f}")
                L.append(f"  slot {state:9s}: {len(g):3d} targets, hit {100 * sum(map(hit, g)) / len(g):5.1f}% | "
                         + "; ".join(parts))
                miss = [c for c in g if not hit(c)]
                if miss:
                    cl = [c for c in miss if c["cleared"] is not None]
                    L.append(f"      misses {len(miss)}: closest approach median {np.median([c['min_d'] for c in miss]):.1f} "
                             f"px; slot emptied before the end in {len(cl)} (pointer then {np.median([c['d_clear'] for c in cl]) if cl else float('nan'):.1f} px "
                             f"from the target, median), still full at the end in "
                             f"{sum(1 for c in miss if c['end_slot'] == 'full')}")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "slot_diag3.txt").write_text(text)
    print(text, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=("run", "summary"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variant", choices=("slot", "noslot"), default="slot")
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "summary":
        summary()
    else:
        run(o.seed, o.variant, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
