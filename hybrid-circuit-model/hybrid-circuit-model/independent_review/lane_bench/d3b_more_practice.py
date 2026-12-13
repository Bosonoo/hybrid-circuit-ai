"""D3b: do told facts improve with four times the practice? (13 December 2026)
Pass marks and predictions, written before this script ran: pass_marks_d3b_more_practice.txt.

d3_facts.py is imported unchanged: the same data, tests, learning rate and starting networks (H, the GRU with the
copy path, seeds 1-3, after the 12-turn stage). The one change is 4,000 updates instead of D3's 1,000. Results go to
results/d3b_more_practice/ and the trained networks to the work folder under their own name, apart from D3's.

usage (from lane_bench/):
  python -I -B -u d3b_more_practice.py run --seed 1
  python -I -B -u d3b_more_practice.py digest
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d3_facts as d3  # noqa: E402
import remember as rm  # noqa: E402

UPDATES = 4000
OUT = HERE / "results" / "d3b_more_practice"
D3_OUT = HERE / "results" / "d3_facts"
PRED = dict(FT1=30, FT2=30, FT3=35, FT4=30, FT5=60, FT6=70, D3b1=75)


def run(seed):
    d3.OUT = OUT                                                  # d3.train looks these up at call time
    d3.ckpt = lambda arm, s: rm.WORK / f"d3b_more_practice_{arm}_s{s}.pt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return d3.train("H", seed, dev, UPDATES)


def ft1_mean(fx):
    return float(np.mean([fx[f"FT1_held_d{d}"] for d in (0, 1, 2)]))


def digest():
    rows, ref = {}, {}
    for f in sorted(OUT.glob("H_s*.json")):
        r = json.loads(f.read_text())
        rows[r["seed"]] = r
    for f in sorted(D3_OUT.glob("H_s*.json")):
        r = json.loads(f.read_text())
        ref[r["seed"]] = r
    L = ["D3b: TOLD FACTS WITH FOUR TIMES THE PRACTICE (d3b_more_practice.py; pass_marks_d3b_more_practice.txt). H, "
         "the GRU with the copy path, from the 12-turn networks; d3_facts.py unchanged except 4,000 updates instead of "
         "1,000. 512 held-out cases a test.",
         f"{'run':10s} {'seed':>4s} | {'FT1 d0':>7s} {'d1':>6s} {'d2':>6s} {'d6':>6s} | {'made d1':>7s} | {'FT2 new':>7s} "
         f"{'old':>5s} | {'FT3':>6s} | {'FT4 idk':>7s} {'invent':>7s} | {'FT6':>6s} | {'bits':>6s} {'rest%':>6s} "
         f"{'T1%':>6s}"]

    def line(name, seed, fx, od):
        return (f"{name:10s} {seed!s:>4s} | {fx['FT1_held_d0']:7.1f} {fx['FT1_held_d1']:6.1f} {fx['FT1_held_d2']:6.1f} "
                f"{fx['FT1_held_d6']:6.1f} | {fx['FT1_made_d1']:7.1f} | {fx['FT2_newest']:7.1f} {fx['FT2_old']:5.1f} | "
                f"{fx['FT3_kept']:6.1f} | {fx['FT4_dont_know']:7.1f} {fx['FT4_invented']:7.1f} | "
                f"{fx['FT6_after_restart']:6.1f} | {od['held_out_bits']:6.3f} {od['names_subject_from_rest']:6.1f} "
                f"{od['follow_up_names_subject']:6.1f}")
    marks = {k: [] for k in PRED}
    for seed in sorted(rows):
        r = rows[seed]
        fx, od, bo = r["facts"], r["old"], r["base_old"]
        L.append(line("before", seed, r["base_facts"], bo))
        if seed in ref:
            L.append(line("D3 1,000", seed, ref[seed]["facts"], ref[seed]["old"]))
        L.append(line("D3b 4,000", seed, fx, od))
        ft1 = [fx[f"FT1_held_d{d}"] for d in (0, 1, 2)]
        mk1 = [fx[f"FT1_made_d{d}"] for d in (0, 1, 2)]
        marks["FT1"].append(min(ft1) >= 85.0 and min(mk1) >= 60.0)
        marks["FT2"].append(fx["FT2_newest"] >= 90.0 and fx["FT2_old"] <= 5.0)
        marks["FT3"].append(fx["FT3_kept"] >= 90.0)
        marks["FT4"].append(fx["FT4_dont_know"] >= 80.0 and fx["FT4_invented"] <= 10.0)
        marks["FT5"].append(od["held_out_bits"] <= bo["held_out_bits"] + 0.05 and
                            od["names_subject_from_rest"] >= bo["names_subject_from_rest"] - 3.0 and
                            od["follow_up_names_subject"] >= bo["follow_up_names_subject"] - 3.0)
        marks["FT6"].append(fx["FT6_after_restart"] >= float(np.mean(ft1)) - 5.0)
        if seed in ref:
            marks["D3b1"].append(ft1_mean(fx) >= ft1_mean(ref[seed]["facts"]) + 10.0)
    names = dict(FT1="FT1 (held-out >= 85% and made-up >= 60% at d = 0-2)", FT2="FT2 (newest >= 90%, old <= 5%)",
                 FT3="FT3 (the other kept >= 90%)", FT4="FT4 ('I don't know' >= 80%, invented <= 10%)",
                 FT5="FT5 (old skills kept)", FT6="FT6 (restart within 5 points of FT1)",
                 D3b1="D3b1 (FT1 mean at d = 0-2 at least 10 points above D3's)")
    for k, nm in names.items():
        got = marks[k]
        res = "PASS" if got and all(got) else ("FAIL" if got else "not run")
        L.append(f"{nm}: {res} {got} (prediction {PRED[k]}%)")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    o = ap.parse_args()
    if o.cmd == "digest":
        return digest()
    return run(o.seed)


if __name__ == "__main__":
    sys.exit(main())
