"""V9s: Y8's eye on the pointer, plus a coarse still picture of the whole screen (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9s_still_view.txt (2:41 am).

PFS = vision_eye.py's PF (event periphery, sharp 32 x 32 eye on the pointer, hand sense) plus the screen at half
resolution as plain brightness: 64 x 64 blocks of 2 x 2 pixels, each the block's mean minus the background, every
tick (4,096 more lanes). Everything else is vision_eye.py's, unchanged: the screen, the teacher, the GRU (384), the
DAgger recipe, the loss. Tests use vision_eye_eval.py's bench (exactly vision_eye.py's run_bench with R0).

usage (from lane_bench/):
  python -I -B -u vision_eye_still.py check
  python -I -B -u vision_eye_still.py train --seed 1 [--updates 3000]
  python -I -B -u vision_eye_still.py test --seed 1
  python -I -B -u vision_eye_still.py digest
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

import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402

SD = 2                      # a still-picture block is SD x SD pixels
SP = ve.S // SD             # the still picture: SP x SP blocks
OUT = HERE / "results" / "eye_still"
_n_inputs, _inputs = ve.n_inputs, ve.inputs


def still(frames):
    """(B, SP * SP): each block's mean brightness minus the background."""
    B = frames.shape[0]
    return (frames.reshape(B, SP, SD, SP, SD).mean(axis=(2, 4)) - ve.BG).reshape(B, -1).astype(np.float32)


def n_inputs(arm):
    return _n_inputs("PF") + SP * SP if arm == "PFS" else _n_inputs(arm)


def inputs(arm, frames, on, off, worlds):
    if arm == "PFS":
        return np.concatenate([_inputs("PF", frames, on, off, worlds), still(frames)], 1).astype(np.float32)
    return _inputs(arm, frames, on, off, worlds)


# vision_eye.py's functions look these up at call time, so its practice, network and bench use the new arm
ve.n_inputs, ve.inputs = n_inputs, inputs
ve.ARMS = tuple(ve.ARMS) + ("PFS",)
ve.OUT = OUT


def oracle_logit(frames, on, off, worlds):
    out = [w.teacher() for w in worlds]
    return np.array([1.0 if o[0] else -1.0 for o in out]), np.array([o[1] for o in out], dtype=np.float64)


def test(seed, dev):
    rules = ["R0"]
    ch = HERE / "results" / "eye_eval" / "choice.json"
    if ch.exists():
        rules = list(dict.fromkeys(["R0", json.loads(ch.read_text())["rule"]]))
    ev.run("PFS", seed, rules, ["E50"], ev.TEST_SEEDS, dev, out=OUT)
    ev.run("PFS", seed, ["R0"], ["E50"], (7,), dev, out=OUT)


def digest():
    L = ["V9s, AN EYE THAT ALSO SEES WHAT DOES NOT MOVE (vision_eye_still.py; pass_marks_v9s_still_view.txt).",
         "PFS = PF + the whole screen at half resolution as plain brightness, every tick. Bench seeds 9-11 (600 streams "
         "a network), the same streams as V9's test of PF; move read as trained (R0).",
         "net arm | V2s% (there at power-on)  V2%    stop px  V3%    V2 median ms | targets at power-on"]
    s1, s2, s3 = [], [], []
    for s in ev.NETS:
        x = ev.load("test", "PFS", s, "R0", "E50", OUT)
        p = ev.load("test", "PF", s, "R0", "E50", ev.OUT)
        for name, r in (("PF ", p), ("PFS", x)):
            if r is None:
                L.append(f" {s}  {name} | missing")
                continue
            L.append(f" {s}  {name} | {r['V2s_hit_within_2s_pct']!s:>7}                  {r['V2_hit_within_2s_pct']:6.2f} "
                     f"{r['stop_err_median_px']!s:>6}   {r['V3_quiet_pct']:6.2f} {r['V2_median_ms']!s:>8} | "
                     f"{r['V2s_targets']}")
        if x is None:
            s1.append(False), s2.append(False), s3.append(False)
            continue
        s1.append(x["V2s_hit_within_2s_pct"] is not None and x["V2s_hit_within_2s_pct"] >= 90.0)
        s2.append(x["V2_hit_within_2s_pct"] >= 90.0 and x["stop_err_median_px"] is not None
                  and x["stop_err_median_px"] <= 1.0)
        s3.append(p is not None and x["V3_quiet_pct"] >= p["V3_quiet_pct"] - 2.0)
    L.append(f"S1 (finds what is already there: V2s >= 90%): {'PASS' if all(s1) else 'FAIL'} {s1} (prediction 50%)")
    L.append(f"S2 (new targets: V2 >= 90%, stop <= 1.0 px): {'PASS' if all(s2) else 'FAIL'} {s2} (prediction 80%)")
    L.append(f"S3 (keeps still no worse: V3 >= PF's - 2): {'PASS' if all(s3) else 'FAIL'} {s3} (prediction 75%)")
    L += ["", "Reported: bench seed 7 (Y8's streams), and the decision rule V9 chose, where tested:"]
    for s in ev.NETS:
        x7 = ev.load("seeds_7", "PFS", s, "R0", "E50", OUT)
        if x7:
            L.append(f" {s}  PFS seed 7 | V2s {x7['V2s_hit_within_2s_pct']}  V2 {x7['V2_hit_within_2s_pct']}  stop "
                     f"{x7['stop_err_median_px']}  V3 {x7['V3_quiet_pct']}")
        for f in sorted((OUT / "test").glob(f"PFS_s{s}_*_E50.json")):
            r = json.loads(f.read_text())
            if r["rule"] != "R0":
                L.append(f" {s}  PFS {r['rule']} | V2s {r['V2s_hit_within_2s_pct']}  V2 {r['V2_hit_within_2s_pct']}  "
                         f"stop {r['stop_err_median_px']}  V3 {r['V3_quiet_pct']}  {r['V2_median_ms']} ms")
    for s in ev.NETS:
        f = OUT / "train" / f"PFS_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = {e["update"]: e for e in tr["log"]}
            a, b = lg.get(tr["updates"] - 500, {}), lg.get(tr["updates"], {})
            L.append(f" {s}  training: {tr['trainable']:,} trainable, {tr['lanes_in']:,} lanes, {tr['seconds']:.0f} s "
                     f"({tr['seconds'] / tr['updates']:.2f} s an update); move loss {a.get('move_loss')} -> "
                     f"{b.get('move_loss')} over the last 500 updates")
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

    # 1. the still picture: a target shows as a block >= 0.40 darker than the background; windows alone never do
    rng = np.random.default_rng(3)
    bad_t = bad_w = 0
    for i in range(400):
        w = ve.World(np.random.default_rng(500 + i), "PFS")
        w.phase, w.timer, w.target = "idle", 10**9, None
        if i % 2 == 0:
            w.wins = []
        w.pos = np.array([2.0, 2.0]) if i % 4 < 2 else np.array([float(ve.S - 3), float(ve.S - 3)])
        while True:                                       # the target clear of the pointer, which is drawn over it
            a = rng.integers(1, ve.S - ve.TS - 1, 2).astype(float)
            if float(np.abs(a + (ve.TS - 1) / 2.0 - w.pos).max()) > 8.0:
                break
        if i % 4 == 1:                                    # a window of any shade under the target
            w.wins.append([int(max(a[0] - 6, 0)), int(max(a[1] - 6, 0)), 20, 20, float(rng.uniform(0.2, 0.8))])
        if float(still(w.render()[None]).min()) <= -0.40:
            bad_w += 1
        w.target = a
        if float(still(w.render()[None]).min()) > -0.40:
            bad_t += 1
    say("1. still picture: every target >= 0.40 darker than the background somewhere; no window alone (400 tries)",
        bad_t == 0 and bad_w == 0, f"({bad_t} targets missed, {bad_w} windows too dark)")
    # 2. PFS's inputs are PF's, lane for lane, then the still picture
    ws = [ve.World(np.random.default_rng(900 + b), "PFS") for b in range(4)]
    fr = np.stack([w.render() for w in ws])
    r = ve.PRetina(4)
    for b, w in enumerate(ws):
        r.reset(b, ve.World(np.random.default_rng(1), "PF").render())   # a different screen: events fire
    on, off = r(fr)
    x = inputs("PFS", fr, on, off, ws)
    xp = _inputs("PF", fr, on, off, ws)
    k = xp.shape[1]
    say("2. PFS inputs = PF inputs, then the still picture", x.shape == (4, n_inputs("PFS")) and
        np.array_equal(x[:, :k], xp) and np.allclose(x[:, k:], still(fr)) and n_inputs("PFS") == k + SP * SP,
        f"({x.shape[1]:,} lanes; PF {k:,}; events {int((on + off).sum())})")
    # 3. the teacher in the loop: hits everything (power-on targets too), stops on it, keeps still
    res = ev.bench(oracle_logit, "PFS", [(7, b) for b in range(60)], "R0", "E50", T=1500)
    good = (res["V2_hit_within_2s_pct"] == 100.0 and res["V3_quiet_pct"] == 100.0 and
            res["V2s_hit_within_2s_pct"] == 100.0 and res["stop_err_median_px"] <= 1.0)
    say("3. PFS: teacher in the loop", good, json.dumps({k: res[k] for k in ev.STD_KEYS}))
    # 4. a few updates train with a finite loss
    torch.manual_seed(1)
    net = ve.EyeNet("PFS", 1).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    pr = ve.Practice(8, 1, "PFS")
    h = torch.zeros(1, 8, ve.H, device=dev)
    t = time.perf_counter()
    losses = []
    for u in range(6):
        X, mv, vel, gz, reset = pr.window(128, 0.0, net, h, 0.5 if u >= 3 else 0.0)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss.detach()))
    say("4. PFS: 6 updates of 8 x 128 ticks", all(math.isfinite(v) for v in losses) and X.shape[-1] == n_inputs("PFS"),
        f"(losses {[round(v, 3) for v in losses]}, {time.perf_counter() - t:.1f} s, {ve.trainable(net):,} trainable)")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFS seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        ve.train("PFS", o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
