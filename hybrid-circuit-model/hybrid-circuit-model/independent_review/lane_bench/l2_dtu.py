#!/usr/bin/env python3
"""L2-dtU: L2-dt (l2_dt.py) practised with uneven typing on an eighth of turns (Y2's second recipe).

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2dtu.txt.

  python -I -B -u l2_dtu.py check                 # the data check; run l2_dt.py check first for the network itself
  python -I -B -u l2_dtu.py train --seed 1        # l2_dt.py's training and tests, on y2_uneven.py's runs
  python -I -B -u l2_dtu.py digest

L2-dt (the layered two-gate circuit that takes no step in a silence and reads the elapsed time at the next heard
character) kept every conversation mark and held after a minute's pause, but uneven typing broke it: with 20-200 ms
between the characters of a question it named the subject in 3-9% of answers. It had never practised that. Here the
one change is the practice data: y2_uneven.UnevenTurns with an eighth of turns typed unevenly (every character of the
question line followed by 0-9 silent characters), as y2_uneven8.py did for H-dt. Network, recipe and tests are
l2_dt.py's, unchanged. Networks: layered_<stage>_dtu_L2_s<seed>.pt; results: results/l2_dtu/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import remember as rm  # noqa: E402
import turns as tn  # noqa: E402
import layered as ly  # noqa: E402
import l2_dt as l2  # noqa: E402
import y2_uneven as y2  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "l2_dtu"
TAG = "dtu_"
SHARE = 0.125
PLAIN_TURNS = tn.Turns


def use_uneven():
    """layered.train_and_eval builds its practice runs with turns.Turns: point that at Y2's UnevenTurns."""
    y2.P_UNEVEN = SHARE
    tn.Turns = y2.UnevenTurns
    l2.OUT = OUT
    l2.TAG = TAG


def cmd_train(seed, dev):
    use_uneven()
    ly.OUT = OUT
    ly.LayeredCircuitNet = lambda arm, V, s, d, width=None, matmul_dtype=None: l2.LayeredDtNet(
        V, s, d, width=width, matmul_dtype=matmul_dtype)
    try:
        ly.train_and_eval("L2", seed, dev, chunk_t=32, chunk_t12=8, tag=TAG)
    finally:
        ly.LayeredCircuitNet = l2._Base
        tn.Turns = PLAIN_TURNS
    net, vocab = l2.load_dt(seed, dev)
    l2.after_training(net, vocab, dev, seed, f"L2dtU_s{seed}", f"timing_L2dtU_s{seed}.json")


def digest():
    """l2_dt.py's marks for L2-dtU, beside L2-dt's (results/l2_dt/), and the uneven-typing mark."""
    lines = ["L2-dtU: L2-dt PRACTISED WITH UNEVEN TYPING ON AN EIGHTH OF TURNS (l2_dtu.py; pass_marks_l2dtu.txt)", "",
             "net     seed | M1    M2/ctrl     C1    T1/ctrl     S2 in/fresh (ratio)  loops | 0 s pair/fol  60 s pair/fol "
             "| uneven typing | 60-turn rounds | marks U1 U2 U3"]
    verdict = []
    for seed in (1, 2, 3):
        for name, out, tag, tname in (("L2-dt", HERE / "results" / "l2_dt", "dt_", "L2dt"),
                                      ("L2-dtU", OUT, TAG, "L2dtU")):
            p = out / f"layered_{tag}L2_s{seed}.json"
            q = out / f"timing_{tname}_s{seed}.json"
            if not (p.exists() and q.exists()):
                lines.append(f"{name:7s} {seed}    | not finished")
                continue
            st = json.loads(p.read_text(encoding="utf-8"))["stages"]
            if "turns12" not in st:
                lines.append(f"{name:7s} {seed}    | 12-turn stage not finished")
                continue
            ev = st["turns12"]["eval"]
            r = l2.timing_row(json.loads(q.read_text(encoding="utf-8")))
            ok = l2.conversation_marks(ev)
            u1 = all(ok.values())
            u2 = r[60][0] >= r[0][0] - 5.0 and r[60][1] >= r[0][1] - 5.0
            u3 = r["slow"] >= r[0][0] - 5.0
            marks = f"{'ok' if u1 else 'x'}  {'ok' if u2 else 'x'}  {'ok' if u3 else 'x'}"
            if name == "L2-dtU":
                verdict.append(u1 and u2 and u3)
            lines.append(f"{name:7s} {seed}    | {ev['M1']:5.1f} {ev['M2']:5.1f}/{ev['M2_ctrl']:4.2f} {ev['C1']:5.1f} "
                         f"{ev['T1']:5.1f}/{ev['T1_ctrl']:4.2f} {ev['S2_in']:5.1f}/{ev['S2_fresh']:5.1f} ({ev['S2_ratio']:5.1f}%) "
                         f"{ev['loops']:5.2f} | {r[0][0]:4.1f}/{r[0][1]:4.1f}     {r[60][0]:4.1f}/{r[60][1]:4.1f}    "
                         f"| {r['slow']:5.1f}         | {' '.join(f'{v:4.1f}' for v in r['rounds'])} | {marks}"
                         + ("" if u1 else f"  missed {[k for k, v in ok.items() if not v]}"))
    lines.append("")
    lines.append(f"L2-dtU: {'PASS' if len(verdict) == 3 and all(verdict) else ('FAIL' if len(verdict) == 3 else 'not judged yet')}"
                 " (prediction 35%)")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def check(dev):
    fails = []

    def ck(ok, msg):
        print(f"selftest {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(msg)

    use_uneven()
    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=3, max_heard=256)
    ck(isinstance(runs, y2.UnevenTurns), "layered.train_and_eval's turns.Turns now builds y2_uneven.UnevenTurns")
    rows = runs.batch(1, 0, 512)
    share = runs.stats["uneven"] / max(1, runs.stats["turns"])
    ck(abs(share - SHARE) < 0.03, f"{runs.stats['uneven']} of {runs.stats['turns']} turns typed unevenly ({share:.3f})")
    x, y, m = (torch.from_numpy(a) for a in rm.make_batch(rows, None, NL, False))
    xc, k, _, _ = l2.compress(x, y, m)
    a_ch, q_ch = int(vocab.encode("A")[0]), int(vocab.encode("Q")[0])
    inside = int(((k >= 1) & (k <= y2.GAP_MAX) & (xc != a_ch) & (xc != q_ch)).sum())
    ck(inside > 0, f"after compress(), {inside} heard characters inside lines carry a short gap (1-9 silent characters)")
    tn.Turns = PLAIN_TURNS
    runs0 = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=3, max_heard=256)
    x0, y0, m0 = (torch.from_numpy(a) for a in rm.make_batch(runs0.batch(1, 0, 512), None, NL, False))
    xc0, k0, _, _ = l2.compress(x0, y0, m0)
    inside0 = int(((k0 >= 1) & (k0 <= y2.GAP_MAX) & (xc0 != a_ch) & (xc0 != q_ch)).sum())
    ck(inside0 < inside / 20, f"plain turns.Turns (as L2-dt practised): {inside0} such characters")
    use_uneven()
    ck(ly.ckpt_path("L2", "turns12", 1, TAG).name == "layered_turns12_dtu_L2_s1.pt" and l2.OUT.name == "l2_dtu"
       and l2.TAG == TAG, "networks layered_<stage>_dtu_L2_s<seed>.pt; results in results/l2_dtu")
    print(f"selftest {'PASS' if not fails else 'FAIL'}", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "train":
        cmd_train(a.seed, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
