"""Second diagnosis for V9f's slot (13 December 2026): can the "where" front end be taught to point at the target at a
blink, and does the slot then hold the right place?
slot_diag.py found that most of the front end's "target" calls come from the pointer's own pulses (its labels count a
tick as a target tick whenever the target's blocks have pulses, and the pointer makes them when it reaches the target),
and that at the wake-up blink it pointed at the target in only 2 of 5 cases. Two changes are tried, alone and together:
  labels "trail": a target tick whose target lies within 10 px of the pointer's last 8 positions is left out of the
                  front end's loss (its pulses may be the pointer's); the other pulse ticks stay "no target here".
  regime "blinky": the front end practises with every window starting at power-on (so a wake-up blink 20-40 ticks
                  later), random blinks in every stream, and target ticks within 5 ticks of a blink counting 4 times.
The slot is simulated as V9f has it, with one change: no setting within 10 px of the pointer's last 8 positions.
Evaluation: V9d's practice driven by the teacher, 32 streams (seed 703), 4 windows of 256 ticks, each starting at
power-on. Reported for each threshold S_ON: settings' precision, recall of targets that showed themselves away from the
pointer, the slot's state 8 ticks after each wake-up blink, random blink and new target, and how often it is useful or
wrong. Nothing here changes vision_eye_slot.py.

usage (from lane_bench/): python -I -B -u slot_diag2.py --seed 1 --labels old|trail --regime plain|blinky
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402
import vision_eye_wakeblink as vw  # noqa: E402
import vision_eye_where as vx  # noqa: E402
import vision_eye_slot as vs  # noqa: E402

OUT = HERE / "results" / "eye_slot" / "diag"
P, D, TS = ve.P, ve.D, ve.TS
P2 = P * P
TRAIL, TRAIL_PX, NEAR_PX, CLEAR_PX, TIMEOUT, LATE = 8, 10.0, 6.0, 4.0, 150, 8
S_GRID = (0.5, 0.7, 0.9, 0.97)
BURST, BLINK_W = 5, 4.0

BLINK = {"mask": None}
HOOK = {"f": None}
_blink = vw.blink
_inputs = ve.inputs
_label = vx.target_label


def blink_rec(retina, frames, which):
    BLINK["mask"] = np.array(which, dtype=bool).copy()
    return _blink(retina, frames, which)


def inputs_trail(arm, frames, on, off, worlds):
    for w in worlds:
        if w.ticks == 0 or not hasattr(w, "trail"):
            w.trail = []
        w.trail.append(w.pos.copy())
        if len(w.trail) > TRAIL:
            del w.trail[0]
    if HOOK["f"] is not None:
        HOOK["f"](on, off, worlds)
    return _inputs(arm, frames, on, off, worlds)


def trail_px(w, pt):
    return min(float(np.linalg.norm(np.asarray(pt) - p)) for p in w.trail)


def label_trail(w, tot_b):
    y = _label(w, tot_b)
    if 0 <= y < P2 and trail_px(w, w.centre()) <= TRAIL_PX:
        return -100
    return y


vw.blink = blink_rec
ve.inputs = inputs_trail


def train_front(seed, dev, regime, updates=400, B=16, T=128, lr=3e-3):
    front = vs.Front(seed).to(dev)
    opt = torch.optim.Adam(front.parameters(), lr=lr)
    pr = vx.PracticeW(B, 700 + seed, arm="PFR")
    if regime == "blinky":
        pr.blink_share = 1.0
    masks = []
    HOOK["f"] = lambda on, off, worlds: masks.append(
        BLINK["mask"].copy() if BLINK["mask"] is not None else np.zeros(len(worlds), dtype=bool))
    n_tgt = n_burst = 0
    t0 = time.perf_counter()
    for u in range(updates):
        masks.clear()
        X, mv, vel, gz, reset, Y = pr.window(T, 1.0 if (u == 0 or regime == "blinky") else vw.POWER_P)
        bm = np.stack(masks, 1)
        burst = bm.copy()
        for k in range(1, BURST + 1):
            burst[:, k:] |= bm[:, :-k]
        maps = torch.from_numpy(X[..., :2 * P2].reshape(-1, 2, P, P)).to(dev)
        lg = front.logits(maps).float()
        y = torch.from_numpy(Y).to(dev).reshape(-1)
        tgt = (y >= 0) & (y < P2)
        oth = y == P2
        ce = F.cross_entropy(lg, y.clamp(min=0), reduction="none")
        wt = torch.ones_like(ce)
        if regime == "blinky":
            wt[torch.from_numpy(burst.reshape(-1)).to(dev)] = BLINK_W
        zero = lg.sum() * 0.0
        loss = ((ce[tgt] * wt[tgt]).sum() / wt[tgt].sum() if tgt.any() else zero) + \
            0.5 * (ce[oth].mean() if oth.any() else zero)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n_tgt += int(tgt.sum())
        n_burst += int((tgt.cpu() & torch.from_numpy(burst.reshape(-1))).sum())
    HOOK["f"] = None
    return front.eval(), n_tgt, n_burst, round(time.perf_counter() - t0, 1)


def evaluate(front, dev, windows=4, T=256):
    B = 32
    pr = vx.PracticeW(B, 703, arm="PFR")
    slots = {s: [None] * B for s in S_GRID}
    st = {s: dict(sets=0, good=0, found=set(), useful=0, wrong=0) for s in S_GRID}
    cases = {k: {s: dict(near=0, wrong=0, empty=0) for s in S_GRID} for k in ("wake", "blink", "onset")}
    n_case = dict(wake=0, blink=0, onset=0)
    pending = [[] for _ in range(B)]
    seen = [set() for _ in range(B)]
    findable, far_ticks, ticks = set(), [0], [0]

    def hook(on, off, worlds):
        dev_ = front.nothing.device
        maps = torch.from_numpy(np.stack([on, off], 1).astype(np.float32)).to(dev_)
        s, x, y = front.read(maps)
        pulses = (on + off).reshape(B, -1).sum(1) > 0
        mask = BLINK["mask"] if BLINK["mask"] is not None else np.zeros(B, dtype=bool)
        for b, w in enumerate(worlds):
            ticks[0] += 1
            if w.ticks == 0:
                for sg in S_GRID:
                    slots[sg][b] = None
                pending[b] = []
                seen[b] = set()
            sb = float(s[b]) if pulses[b] else 0.0
            spot = (np.array([x[b], y[b]]) + 1.0) * (ve.S / 2.0)
            far_spot = trail_px(w, spot) > TRAIL_PX
            key = tc = None
            if w.target is not None:
                key = (b, int(w.target[0]), int(w.target[1]))
                tc = w.centre()
                ax, ay = int(w.target[0]), int(w.target[1])
                tot = (on + off)[b]
                lit = tot[ay // D:(ay + TS - 1) // D + 1, ax // D:(ax + TS - 1) // D + 1].sum() > 0
                far_t = trail_px(w, tc) > TRAIL_PX
                if lit and far_t:
                    findable.add(key)
                rt = pr.reset_targets.get(int(b))
                pon = rt is not None and rt[0] is not None and np.array_equal(np.asarray(rt[0]), w.target)
                if mask[b] and far_t:
                    kind = "wake" if (pon and pr.wake[b] == w.ticks) else "blink"
                    pending[b].append((kind, w.ticks + LATE, key))
                    n_case[kind] += 1
                if key not in seen[b]:
                    seen[b].add(key)
                    if not pon and far_t:
                        pending[b].append(("onset", w.ticks + LATE, key))
                        n_case["onset"] += 1
            hand = w.pos
            for sg in S_GRID:
                if sb > sg and far_spot:
                    st[sg]["sets"] += 1
                    if tc is not None and float(np.linalg.norm(spot - tc)) <= NEAR_PX:
                        st[sg]["good"] += 1
                        st[sg]["found"].add(key)
                    slots[sg][b] = [spot, 0]
                sl = slots[sg][b]
                if sl is not None:
                    sl[1] += 1
                    if float(np.linalg.norm(hand - sl[0])) <= CLEAR_PX or sl[1] > TIMEOUT:
                        slots[sg][b] = None
                sl = slots[sg][b]
                near = sl is not None and tc is not None and float(np.linalg.norm(sl[0] - tc)) <= NEAR_PX
                if tc is not None and float(np.linalg.norm(tc - hand)) > TRAIL_PX:
                    st[sg]["useful"] += int(near)
                if sl is not None and not near:
                    st[sg]["wrong"] += 1
            if tc is not None and float(np.linalg.norm(tc - hand)) > TRAIL_PX:
                far_ticks[0] += 1
            keep = []
            for kind, due, k in pending[b]:
                if w.ticks < due:
                    keep.append((kind, due, k))
                    continue
                for sg in S_GRID:
                    sl = slots[sg][b]
                    if sl is None:
                        cases[kind][sg]["empty"] += 1
                    elif key == k and float(np.linalg.norm(sl[0] - tc)) <= NEAR_PX:
                        cases[kind][sg]["near"] += 1
                    else:
                        cases[kind][sg]["wrong"] += 1
            pending[b] = keep

    HOOK["f"] = hook
    for _ in range(windows):
        pr.window(T, 1.0)
    HOOK["f"] = None
    return st, cases, n_case, findable, far_ticks[0], ticks[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--labels", choices=("old", "trail"), default="old")
    ap.add_argument("--regime", choices=("plain", "blinky"), default="plain")
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.labels == "trail":
        vx.target_label = label_trail
    front, n_tgt, n_burst, secs = train_front(o.seed, dev, o.regime, o.updates)
    name = f"{o.labels}_{o.regime}_s{o.seed}"
    print(f"{time.strftime('%H:%M:%S')} {name}: front end {o.updates} updates in {secs:.0f} s; {n_tgt} target ticks in its "
          f"loss, {n_burst} of them within {BURST} ticks of a blink", flush=True)
    vx.target_label = _label
    st, cases, n_case, findable, far_ticks, ticks = evaluate(front, dev)
    print(f"evaluation: {ticks} stream-ticks; {len(findable)} targets showed themselves over {TRAIL_PX:.0f} px from the "
          f"pointer's trail; {far_ticks} stream-ticks with a target over {TRAIL_PX:.0f} px from the pointer; cases: " +
          ", ".join(f"{k} {v}" for k, v in n_case.items()), flush=True)
    print("S_ON | settings prec% recall% | slot useful% wrong% | wake near/wrong/empty | blink near/wrong/empty | "
          "onset near/wrong/empty")
    res = {}
    for sg in S_GRID:
        a = st[sg]
        prec = 100 * a["good"] / max(a["sets"], 1)
        rec = 100 * len(a["found"] & findable) / max(len(findable), 1)
        use = 100 * a["useful"] / max(far_ticks, 1)
        wrong = 100 * a["wrong"] / max(ticks, 1)
        c = {k: cases[k][sg] for k in cases}
        res[str(sg)] = dict(settings=a["sets"], precision_pct=round(prec, 1), recall_pct=round(rec, 1),
                            useful_pct=round(use, 1), wrong_pct=round(wrong, 2), cases=c)
        print(f"{sg:<4} | {a['sets']:6d} {prec:5.1f} {rec:6.1f} | {use:6.1f} {wrong:6.2f} | " +
              " | ".join(f"{c[k]['near']:3d}/{c[k]['wrong']:3d}/{c[k]['empty']:3d}" for k in ("wake", "blink", "onset")),
              flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"slot_diag2_{name}.json").write_text(json.dumps(dict(
        seed=o.seed, labels=o.labels, regime=o.regime, front_updates=o.updates, front_seconds=secs,
        target_ticks=n_tgt, burst_target_ticks=n_burst, eval_stream_ticks=ticks, findable=len(findable),
        far_ticks=far_ticks, cases=n_case, trail=TRAIL, trail_px=TRAIL_PX, near_px=NEAR_PX, late=LATE, res=res),
        indent=1))
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
