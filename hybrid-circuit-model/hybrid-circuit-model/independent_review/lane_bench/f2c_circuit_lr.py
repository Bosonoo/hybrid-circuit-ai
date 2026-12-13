"""F2c: the circuit's learning rate by size (14 December 2026).
Pass marks and predictions, written before this script ran: pass_marks_f2c_circuit_lr.txt.

The owner chose the circuit as v1's language core. F2 (scaling_v1.py) trained it at one learning rate, 0.02, and found
it gained only 0.0118 bits a character from 7.4M to 28.0M numbers; F2b showed a lower rate rescuing the GRU at 28M.
This run trains scaling_check.py's L2LM at widths 524 and 1048 at three learning rates each, through scaling_v1.run
unchanged except the length (100 million characters, 6,103 updates, F2's cosine fitted to that length).

Arms (seed 1): A1-A3 width 524 at lr 0.02, 0.008, 0.003; B1-B3 width 1048 at the same rates.
Each arm is tagged L2_w<code>_s1 (codes 3001-3006) so its checkpoint never meets F2's.

usage (from lane_bench/):
  python -I -B -u f2c_circuit_lr.py check
  python -I -B -u f2c_circuit_lr.py run --arm B2
  python -I -B -u f2c_circuit_lr.py digest
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scaling_check as sc  # noqa: E402  (L2LM; imported unchanged)
import scaling_v1 as sv  # noqa: E402  (data, schedule, run loop; imported unchanged)
import talk  # noqa: E402

OUT = HERE / "results" / "f2c_circuit_lr"
UPDATES = 100_000_000 // (sv.B * sv.L)          # 6,103 updates of 128 x 128 characters
ARMS = {"A1": (524, 0.02, 3001), "A2": (524, 0.008, 3002), "A3": (524, 0.003, 3003),
        "B1": (1048, 0.02, 3004), "B2": (1048, 0.008, 3005), "B3": (1048, 0.003, 3006)}
MARGIN = 0.02
PRED = dict(LR1=60, LR2=45)


def make(arm, V, dev, seed=1):
    width, lr, _ = ARMS[arm]
    net = sc.L2LM(V, seed=seed, dev=dev, width=width, matmul_dtype=torch.bfloat16)
    return net, net.active_trainable_count(), lr


def run(arm, updates, dev):
    width, lr, code = ARMS[arm]

    def build(_arm, _width, V, dev_, seed=1):
        return make(arm, V, dev_, seed)

    sv.build = build                    # scaling_v1.run looks both names up at call time
    sv.OUT = OUT
    print(f"F2c {arm}: width {width}, lr {lr}, {updates} updates; results tagged L2_w{code}_s1", flush=True)
    return sv.run("L2", code, updates, dev, seed=1)


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    vocab, val_ids, _ = sv.vocab_and_val()
    V = vocab.size
    sizes = {a: make(a, V, "cpu")[1] for a in ARMS}
    say("1. widths 524 and 1048 have F2's numbers (7,418,002 and 28,007,010)",
        all(sizes[a] == (7_418_002 if ARMS[a][0] == 524 else 28_007_010) for a in ARMS),
        "(" + "; ".join(f"{a} {n:,}" for a, n in sizes.items()) + ")")
    say("2. 6,103 updates are 100 million characters", abs(UPDATES * sv.B * sv.L - 100_000_000) < sv.B * sv.L,
        f"({UPDATES * sv.B * sv.L:,})")
    say("3. tags never meet F2's checkpoints", all(ARMS[a][2] not in sv.WIDTHS for a in ARMS))
    if dev == "cuda":
        ids = sv.train_ids(vocab)
        per = (len(ids) - 1) // sv.B
        starts = np.arange(sv.B, dtype=np.int64) * per
        xb, yb = (torch.from_numpy(z).to(dev) for z in sv.batch(ids, starts, 0))
        for arm in ("A2", "B2"):
            net, _, lr = make(arm, V, dev)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            st = net.start(16)
            lg, _ = net.forward_seq(xb[:16], st, 2, talk.CHAR_S / 2, ckpt=True)
            loss = F.cross_entropy(lg.reshape(-1, V).float(), yb[:16].reshape(-1)) / sv.LN2
            loss.backward()
            opt.step()
            say(f"4. one {arm} update runs", math.isfinite(float(loss)), f"(loss {float(loss):.3f} bits)")
            del net, opt
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def digest():
    rows = {}
    for arm, (_, _, code) in ARMS.items():
        f = OUT / f"L2_w{code}_s1.json"
        if f.exists():
            rows[arm] = json.loads(f.read_text())
    L = ["F2c: THE CIRCUIT'S LEARNING RATE BY SIZE (f2c_circuit_lr.py; pass_marks_f2c_circuit_lr.txt). scaling_check.py's "
         "L2LM on the first 100 million characters of TinyStories-train.txt through scaling_v1.run (F2's cosine fitted "
         "to 6,103 updates); held-out = scaling_check.py's split of TinyStories-valid.txt, bits per character at S = 4.",
         f"{'arm':4s} {'width':>5s} {'lr':>6s} {'params':>12s} {'held-out':>9s}  {'curve (every 2,000 updates)':30s} "
         f"{'train h':>8s} card"]
    for arm, (w, lr, _) in ARMS.items():
        r = rows.get(arm)
        if not r:
            L.append(f"{arm:4s} {w:5d} {lr:6.3f} (not run)")
            continue
        cur = " ".join(f"{e['val_bpc']:.4f}" for e in r["curve"])
        L.append(f"{arm:4s} {w:5d} {lr:6.3f} {r['params']:12,d} {r['val_bpc']!s:>9s}  {cur:30s} "
                 f"{r['train_seconds'] / 3600:8.2f} {r['gpu']}")
    L.append("Reference, F2 at lr 0.02 on 400 million characters: 7.4M 1.1641 (1.3146 at 100M), 28.0M 1.1523 "
             "(1.3031 at 100M).")
    done = {a: r["val_bpc"] for a, r in rows.items() if r.get("val_bpc") is not None and math.isfinite(r["val_bpc"])}
    a_arms = [a for a in ARMS if a.startswith("A")]
    b_arms = [a for a in ARMS if a.startswith("B")]
    if all(a in done for a in ARMS):
        best_a = min(a_arms, key=done.get)
        best_b = min(b_arms, key=done.get)
        lr1 = done[best_b] <= done["B1"] - MARGIN
        lr2 = done[best_b] <= done[best_a] - MARGIN
        L.append(f"Best 7.4M arm: {best_a} (lr {ARMS[best_a][1]}, {done[best_a]}); best 28M arm: {best_b} "
                 f"(lr {ARMS[best_b][1]}, {done[best_b]})")
        L.append(f"LR1 (the best 28M arm >= {MARGIN} below B1): {'PASS' if lr1 else 'FAIL'} "
                 f"({done['B1'] - done[best_b]:+.4f}; prediction {PRED['LR1']}%)")
        L.append(f"LR2 (the best 28M arm >= {MARGIN} below the best 7.4M arm): {'PASS' if lr2 else 'FAIL'} "
                 f"({done[best_a] - done[best_b]:+.4f}; prediction {PRED['LR2']}%)")
        L.append("What it changes (fixed before the run): " + (
            f"Stage 1 trains the 28M circuit at lr {ARMS[best_b][1]}, after a three-seed confirmation at full length."
            if lr2 else
            f"Stage 1 trains the 7.4M circuit at lr {ARMS[best_a][1]}; the USD 500 after v1 goes to text, not size."))
    else:
        L.append(f"Not judged yet: {len(done)} of {len(ARMS)} arms finished.")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", default="A1", choices=tuple(ARMS))
    ap.add_argument("--updates", type=int, default=UPDATES)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        return digest()
    return run(o.arm, o.updates, dev)


if __name__ == "__main__":
    sys.exit(main())
