"""F2b: how should the GRU core grow to v1's size? (13 December 2026)
Pass marks and predictions, written before this script ran: pass_marks_f2b_gru_shape.txt.

F2 (scaling_v1.py) found its one-layer GRU of 28.0M numbers (hidden 3012, lr 0.002) worse on held-out text than the
7.4M one (1.0851 against 1.0013 bits a character), with a higher training loss too: it under-trained. v1's core is the
GRU with the copy path (the v1 gate's item 1), so its shape at v1's size matters. This run trains four GRUs of about
28.0M numbers through scaling_v1.run, unchanged: the same 400 million characters, schedule, clipping and held-out
text. Only the network and its learning rate differ.

Arms (seed 1):
  G1h  one layer, hidden 3012, lr 0.001
  G1q  one layer, hidden 3012, lr 0.0005
  G2   two layers, hidden 1749, lr 0.002
  G3   three layers, hidden 1357, lr 0.002

usage (from lane_bench/):
  python -I -B -u f2b_gru_shape.py check
  python -I -B -u f2b_gru_shape.py run --arm G2
  python -I -B -u f2b_gru_shape.py digest
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scaling_check as sc  # noqa: E402  (L2LM, for the size target)
import scaling_v1 as sv  # noqa: E402  (data, schedule, run loop; imported unchanged)
from lang.baselines import GRULM, matched_hidden  # noqa: E402

OUT = HERE / "results" / "f2b_gru_shape"
TARGET = 28_007_010                    # F2's L2 w1048, to which its 28.0M GRU was matched
ARMS = {"G1h": (1, 0.001, 2001), "G1q": (1, 0.0005, 2002), "G2": (2, 0.002, 2003), "G3": (3, 0.002, 2004)}
DESC = {"G1h": "one layer, lr 0.001", "G1q": "one layer, lr 0.0005", "G2": "two layers, lr 0.002",
        "G3": "three layers, lr 0.002"}
REF = (("one layer, lr 0.002, 2.06M (F2)", 1.1055), ("one layer, lr 0.002, 7.41M (F2)", 1.0013),
       ("one layer, lr 0.002, 28.0M (F2)", 1.0851))
GB1_BAR = 0.9813


class GRUkLM(nn.Module):
    """lang.baselines.GRULM with k stacked layers (k = 1 is GRULM exactly)."""

    def __init__(self, V, H, k):
        super().__init__()
        self.V = V
        self.gru = nn.GRU(V, H, num_layers=k, batch_first=True)
        self.out = nn.Linear(H, V)

    def forward(self, x, h=None):
        o, h = self.gru(F.one_hot(x, self.V).float(), h)
        return self.out(o), h


def hidden_for(V, k, target=TARGET):
    """Hidden size whose k-layer GRU LM has about `target` numbers: (6k-3)H^2 + (4V+6k)H + V."""
    a, b = 6 * k - 3, 4 * V + 6 * k
    return int(round((-b + math.sqrt(b * b + 4 * a * (target - V))) / (2 * a)))


def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def make(arm, V, dev, seed=1):
    k, lr, _ = ARMS[arm]
    torch.manual_seed(seed)
    net = GRUkLM(V, hidden_for(V, k), k).to(dev)
    return net, count(net), lr


def run(arm, updates, dev):
    k, lr, code = ARMS[arm]

    def build(_arm, _width, V, dev_, seed=1):
        return make(arm, V, dev_, seed)

    sv.build = build                    # scaling_v1.run looks both names up at call time
    sv.OUT = OUT
    print(f"F2b {arm}: {DESC[arm]}, hidden {hidden_for(64, k)}; results tagged GRU_w{code}_s1", flush=True)
    return sv.run("GRU", code, updates, dev, seed=1)


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    vocab, val_ids, _ = sv.vocab_and_val()
    V = vocab.size
    n_l2 = sc.L2LM(V, seed=1, dev="cpu", width=1048).active_trainable_count()
    sizes = {a: make(a, V, "cpu")[1] for a in ARMS}
    say("1. each arm within 1% of 28,007,010, and one layer's hidden is F2's",
        n_l2 == TARGET and all(abs(n - TARGET) / TARGET < 0.01 for n in sizes.values())
        and hidden_for(V, 1) == matched_hidden(V, n_l2),
        "(" + "; ".join(f"{a} {n:,} (hidden {hidden_for(V, ARMS[a][0])})" for a, n in sizes.items())
        + f"; F2's hidden {matched_hidden(V, n_l2)})")
    say("2. one layer has GRULM's count for the same hidden size",
        count(GRUkLM(V, 3012, 1)) == count(GRULM(V, 3012)), f"({count(GRULM(V, 3012)):,})")
    net = GRUkLM(V, 96, 3)                       # on the processor, in 32-bit: no TF32 rounding in this test
    x = torch.randint(0, V, (4, 160))
    with torch.no_grad():
        a, _ = net(x)
        b1, h = net(x[:, :80])
        b2, _ = net(x[:, 80:], h)
    err = float((a - torch.cat([b1, b2], 1)).abs().max())
    say("3. state carries across calls", err < 1e-5, f"(max difference {err:.2e})")
    if dev == "cuda":
        ids = sv.train_ids(vocab)
        per = (len(ids) - 1) // sv.B
        starts = np.arange(sv.B, dtype=np.int64) * per
        xb, yb = (torch.from_numpy(z).to(dev) for z in sv.batch(ids, starts, 0))
        for arm in ARMS:
            net, _, lr = make(arm, V, dev)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            lg, _ = net(xb[:16], None)
            loss = F.cross_entropy(lg.reshape(-1, V), yb[:16].reshape(-1)) / sv.LN2
            loss.backward()
            opt.step()
            say(f"4. one {arm} update runs", math.isfinite(float(loss)), f"(loss {float(loss):.3f} bits)")
            del net, opt
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def digest():
    rows = {}
    for arm, (_, _, code) in ARMS.items():
        f = OUT / f"GRU_w{code}_s1.json"
        if f.exists():
            rows[arm] = json.loads(f.read_text())

    def at(r, chars):
        best = None
        for e in r["curve"]:
            if e["chars"] <= chars:
                best = e["val_bpc"]
        return best

    L = ["F2b: HOW THE GRU CORE SHOULD GROW TO v1's SIZE (f2b_gru_shape.py; pass_marks_f2b_gru_shape.txt). GRUs of "
         "about 28.0M numbers on F2's 400 million characters of TinyStories-train.txt, through scaling_v1.run "
         "unchanged; held-out = scaling_check.py's split of TinyStories-valid.txt, bits per character.",
         f"{'arm':4s} {'shape':24s} {'params':>12s} {'held-out':>9s} {'at 100M':>8s} {'at 200M':>8s} {'train h':>8s} card"]
    for arm in ARMS:
        r = rows.get(arm)
        if not r:
            L.append(f"{arm:4s} {DESC[arm]:24s} (not run)")
            continue
        L.append(f"{arm:4s} {DESC[arm]:24s} {r['params']:12,d} {r['val_bpc']!s:>9s} {at(r, 100_000_000)!s:>8s} "
                 f"{at(r, 200_000_000)!s:>8s} {r['train_seconds'] / 3600:8.2f} {r['gpu']}")
    L.append("Reference, F2 (13 December): " + "; ".join(f"{d} {v}" for d, v in REF))
    done = {a: r["val_bpc"] for a, r in rows.items() if r.get("val_bpc") is not None}
    if len(done) == len(ARMS):
        best = min(done, key=done.get)
        gb1 = done[best] <= GB1_BAR
        L.append(f"GB1 (the best arm <= {GB1_BAR}, 0.02 below the 7.4M GRU): {'PASS' if gb1 else 'FAIL'} "
                 f"(best {best}, {DESC[best]}: {done[best]}; prediction 70%)")
        L.append(f"Best arm: {best} (predictions: G2 40%, G3 25%, G1h 25%, G1q 10%)")
        L.append("What it changes (fixed before the run): " + (
            f"v1's core takes {best}'s shape and learning rate for Stage 1." if gb1 else
            "v1's core starts Stage 1 at about 7.4M numbers, and grows only after a sweep finds a recipe."))
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", default="G2", choices=tuple(ARMS))
    ap.add_argument("--updates", type=int, default=sv.N_CHARS // (sv.B * sv.L))
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        return digest()
    return run(o.arm, o.updates, dev)


if __name__ == "__main__":
    sys.exit(main())
