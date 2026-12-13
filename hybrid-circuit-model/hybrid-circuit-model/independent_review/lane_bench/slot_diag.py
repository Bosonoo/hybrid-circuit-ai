"""Where do the slot's settings land? A diagnosis after V9f's selftest 3 failed (13 December 2026).
Trains the "where" front end as V9f's real run does (400 updates), then drives V9d's practice with the teacher for 3
windows of 256 ticks (32 streams, practice seed 703, as selftest 3) and records, on every tick with pulses, the front
end's s and the place it points to, the pointer, the target and whether the stream blinked. It prints the precision
and recall of slot settings for a grid of thresholds (s > S_ON) and pointer gates (no setting within R px of the
pointer), and where the false settings come from. Nothing here changes vision_eye_slot.py.

usage (from lane_bench/): python -I -B -u slot_diag.py --seed 1 [--updates 400] [--threads 2]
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
import vision_eye_wakeblink as vw  # noqa: E402
import vision_eye_where as vx  # noqa: E402
import vision_eye_slot as vs  # noqa: E402

OUT = HERE / "results" / "eye_slot" / "diag"
NEAR_PX = 6.0
S_GRID = (0.5, 0.7, 0.9, 0.97)
R_GRID = (0.0, 6.0, 8.0, 10.0, 12.0)
REC = []
SEEN = set()
BLINK = {"mask": None}
_blink = vw.blink


def blink_rec(retina, frames, mask):
    BLINK["mask"] = np.array(mask, dtype=bool).copy()
    return _blink(retina, frames, mask)


def recorder(front, pr):
    def lanes(on, off, worlds):
        B = len(worlds)
        dev = front.nothing.device
        maps = torch.from_numpy(np.stack([on, off], 1).astype(np.float32)).to(dev)
        s, x, y = front.read(maps)
        npulse = ((on + off).reshape(B, -1) > 0).sum(1)
        mask = BLINK["mask"] if BLINK["mask"] is not None else np.zeros(B, dtype=bool)
        for b, w in enumerate(worlds):
            if w.target is not None:
                SEEN.add((b, int(w.target[0]), int(w.target[1])))
            if npulse[b] == 0:
                continue
            hand = w.pos / (ve.S / 2.0) - 1.0
            pt = np.array([x[b], y[b]])
            d_hand = float(np.linalg.norm(pt - hand)) / vs.UNIT
            if w.target is not None:
                tc = w.centre() / (ve.S / 2.0) - 1.0
                d_tgt = float(np.linalg.norm(pt - tc)) / vs.UNIT
                rt = pr.reset_targets.get(int(b))
                pon = bool(rt is not None and rt[0] is not None and np.array_equal(np.asarray(rt[0]), w.target))
                tgt = (b, int(w.target[0]), int(w.target[1]))
                t_hand = float(np.linalg.norm(tc - hand)) / vs.UNIT
            else:
                d_tgt, pon, tgt, t_hand = None, False, None, None
            wake = bool(pr.wake[b] >= 0 and w.ticks == pr.wake[b])
            REC.append((float(s[b]), d_hand, d_tgt, tgt, int(npulse[b]), bool(mask[b]), wake, pon, t_hand))
        return np.zeros((B, 3), dtype=np.float32)
    return lanes


def table(rec, s_on, r):
    sets = [z for z in rec if z[0] > s_on and z[1] > r]
    good = [z for z in sets if z[2] is not None and z[2] <= NEAR_PX]
    found = set(z[3] for z in good)
    return len(sets), len(good), len(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    front, acc, ns, secs = vs.train_front(o.seed, dev, updates=o.updates)
    front.eval()
    print(f"{time.strftime('%H:%M:%S')} front end s{o.seed}, {o.updates} updates: within one block of the target on "
          f"{100 * acc:.1f}% of {ns} target ticks of 4 fresh windows ({secs:.0f} s)", flush=True)
    vw.blink = blink_rec
    pr = vx.PracticeW(32, 703, arm="PFRg")
    vs.slot_lanes = recorder(front, pr)
    for _ in range(3):
        pr.window(256, vw.POWER_P)
    rec = REC
    n_seen = len(SEEN)
    print(f"{len(rec)} stream-ticks with pulses; {n_seen} targets on screen", flush=True)
    grid = {}
    print("S_ON  R px | settings  near a target  precision% | targets found  recall%")
    for s_on in S_GRID:
        for r in R_GRID:
            n, g, f = table(rec, s_on, r)
            grid[f"{s_on}_{r}"] = dict(settings=n, near=g, found=f, precision_pct=round(100 * g / max(n, 1), 1),
                                       recall_pct=round(100 * f / max(n_seen, 1), 1))
            print(f"{s_on:<5} {r:4.0f} | {n:8d}  {g:12d}  {100 * g / max(n, 1):9.1f} | {f:13d}  {100 * f / max(n_seen, 1):7.1f}")
    # where the false settings come from (s > 0.5, no pointer gate)
    false = [z for z in rec if z[0] > 0.5 and not (z[2] is not None and z[2] <= NEAR_PX)]
    cats = dict(near_pointer=0, blink_no_target=0, blink_target_elsewhere=0, no_target=0, target_elsewhere=0)
    for z in false:
        if z[1] <= 8.0:
            cats["near_pointer"] += 1
        elif z[5]:
            cats["blink_no_target" if z[3] is None else "blink_target_elsewhere"] += 1
        else:
            cats["no_target" if z[3] is None else "target_elsewhere"] += 1
    print(f"false settings at s > 0.5, no gate: {len(false)}: " + ", ".join(f"{k} {v}" for k, v in cats.items()))
    # the pointer's own pulses: s on ticks whose target is absent or far, by distance of the pointed spot from the pointer
    far = [z for z in false if z[1] > 8.0]
    if far:
        npl = np.array([z[4] for z in far])
        print(f"false settings over 8 px from the pointer: {len(far)}; pulse blocks median {np.median(npl):.0f}, "
              f"quartiles {np.percentile(npl, 25):.0f}-{np.percentile(npl, 75):.0f}", flush=True)
    true = [z for z in rec if z[0] > 0.5 and z[2] is not None and z[2] <= NEAR_PX]
    if true:
        npl = np.array([z[4] for z in true])
        print(f"true settings: {len(true)}; pulse blocks median {np.median(npl):.0f}, quartiles "
              f"{np.percentile(npl, 25):.0f}-{np.percentile(npl, 75):.0f}; pointer within 8 px of the target on "
              f"{sum(1 for z in true if z[8] is not None and z[8] <= 8.0)}", flush=True)
    # the wake-up blink with a power-on target on screen: what the slot would hold
    wk = [z for z in rec if z[6] and z[7]]
    wk_s = np.array([z[0] for z in wk]) if wk else np.zeros(0)
    wk_near = sum(1 for z in wk if z[2] is not None and z[2] <= NEAR_PX)
    wk_set = {f"{s_on}": sum(1 for z in wk if z[0] > s_on and z[2] is not None and z[2] <= NEAR_PX) for s_on in S_GRID}
    print(f"wake-up blinks with a power-on target on screen: {len(wk)}; front end's place within 6 px of it on {wk_near}; "
          f"s median {np.median(wk_s) if len(wk) else float('nan'):.3f}; slot set near it at s > " +
          ", ".join(f"{k}: {v}" for k, v in wk_set.items()), flush=True)
    # s on ticks with no target on screen, outside blinks and away from the pointer
    nt = np.array([z[0] for z in rec if z[3] is None and not z[5] and z[1] > 8.0])
    if len(nt):
        print(f"no target, no blink, place over 8 px from the pointer: {len(nt)} ticks; s median {np.median(nt):.3f}, "
              f"90th percentile {np.percentile(nt, 90):.3f}, share over 0.5 {100 * float((nt > 0.5).mean()):.1f}%", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"slot_diag_s{o.seed}.json").write_text(json.dumps(dict(
        seed=o.seed, front_updates=o.updates, front_near_pct=round(100 * acc, 2), practice_seed=703, streams=32,
        windows=3, ticks=256, pulse_ticks=len(rec), targets_seen=n_seen, grid=grid, false_at_05=cats,
        wake_blinks_with_target=len(wk), wake_place_near=wk_near, wake_set_near=wk_set,
        seconds=round(time.perf_counter() - t0, 1)), indent=1))
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
