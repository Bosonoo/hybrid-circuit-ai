"""D3d: fresh-value fact practice on the circuit (14 December 2026).
Pass marks and predictions, written before this script ran: pass_marks_d3d_circuit_fresh.txt.

D3c's recipe exactly (d3c_fresh_values.FreshFacts: 70% of practice values are fresh made-up words; d3_facts.py
unchanged: 1,000 updates, half fact runs, D3's tests), on the circuit L2-dt (seeds 1-3, from
layered_turns12_dt_L2_s<seed>.pt as in D3) instead of the GRU. Results go to results/d3d_circuit_fresh/ and the
networks to the work folder under their own name.

usage (from lane_bench/):
  python -I -B -u d3d_circuit_fresh.py check
  python -I -B -u d3d_circuit_fresh.py run --seed 1
  python -I -B -u d3d_circuit_fresh.py digest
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
import d3c_fresh_values as d3c  # noqa: E402  (FreshFacts and its check; imported unchanged)
import remember as rm  # noqa: E402

OUT = HERE / "results" / "d3d_circuit_fresh"
D3_OUT = HERE / "results" / "d3_facts"
D3C_OUT = HERE / "results" / "d3c_fresh_values"
ARM = "L2dt"
PRED = dict(FT1=10, FT2=15, FT3=10, FT4=5, FT5=50, FT6=60, D3d1=60, D3d2=30)


def patch():
    d3.Facts = d3c.FreshFacts                                    # d3.train looks these up at call time
    d3.OUT = OUT
    d3.ckpt = lambda arm, s: rm.WORK / f"d3d_circuit_fresh_{arm}_s{s}.pt"


def ft1_mean(fx):
    return float(np.mean([fx[f"FT1_held_d{d}"] for d in (0, 1, 2)]))


def line(name, seed, fx, od):
    return (f"{name:12s} {seed!s:>4s} | {fx['FT1_held_d0']:7.1f} {fx['FT1_held_d1']:6.1f} {fx['FT1_held_d2']:6.1f} | "
            f"{fx['FT1_made_d0']:7.1f} {fx['FT1_made_d1']:6.1f} {fx['FT1_made_d2']:6.1f} | {fx['FT2_newest']:7.1f} "
            f"{fx['FT2_old']:5.1f} | {fx['FT3_kept']:6.1f} | {fx['FT4_dont_know']:7.1f} {fx['FT4_invented']:7.1f} | "
            f"{fx['FT6_after_restart']:6.1f} | {od['held_out_bits']:6.3f} {od['names_subject_from_rest']:6.1f} "
            f"{od['follow_up_names_subject']:6.1f}")


def load(folder, arm):
    rows = {}
    for f in sorted(folder.glob(f"{arm}_s*.json")):
        r = json.loads(f.read_text())
        rows[r["seed"]] = r
    return rows


def digest():
    rows, ref, gru = load(OUT, ARM), load(D3_OUT, ARM), load(D3C_OUT, "H")
    L = ["D3d: FRESH-VALUE FACT PRACTICE ON THE CIRCUIT (d3d_circuit_fresh.py; pass_marks_d3d_circuit_fresh.txt). "
         "L2-dt from the 12-turn networks; D3c's recipe (70% of practice values fresh made-up words), d3_facts.py "
         "unchanged. 1,000 updates, as D3. 512 held-out cases a test.",
         f"{'run':12s} {'seed':>4s} | {'FT1 d0':>7s} {'d1':>6s} {'d2':>6s} | {'made d0':>7s} {'d1':>6s} {'d2':>6s} | "
         f"{'FT2 new':>7s} {'old':>5s} | {'FT3':>6s} | {'FT4 idk':>7s} {'invent':>7s} | {'FT6':>6s} | {'bits':>6s} "
         f"{'rest%':>6s} {'T1%':>6s}"]
    marks = {k: [] for k in PRED}
    for seed in sorted(rows):
        r = rows[seed]
        fx, od, bo = r["facts"], r["old"], r["base_old"]
        if seed in ref:
            L.append(line("D3 circuit", seed, ref[seed]["facts"], ref[seed]["old"]))
        L.append(line("D3d circuit", seed, fx, od))
        if seed in gru:
            L.append(line("D3c GRU", seed, gru[seed]["facts"], gru[seed]["old"]))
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
            marks["D3d1"].append(ft1_mean(fx) >= ft1_mean(ref[seed]["facts"]) + 10.0)
        marks["D3d2"].append(fx["FT1_held_d0"] >= 80.0)
    for k in PRED:
        got = marks[k]
        res = "PASS" if got and all(got) else ("FAIL" if got else "not run")
        L.append(f"{k}: {res} {got} (prediction {PRED[k]}%)")
    if marks["D3d1"] and len(marks["D3d1"]) == 3:
        L.append("What it changes (fixed before the run): " + (
            "Stage 2 practises told facts with fresh values on the circuit, as planned." if all(marks["D3d1"]) else
            "practice alone does not fix the circuit's copying; Gemini's fact slots carry told facts, and the first "
            "Stage 2 test is the slots on the circuit with this practice."))
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    o = ap.parse_args()
    patch()
    if o.cmd == "check":
        ok = d3c.check() == 0
        start = [rm.WORK / f"layered_turns12_dt_L2_s{s}.pt" for s in (1, 2, 3)]
        print(f"{'ok  ' if ok else 'FAIL'} D3c's practice values check; starting networks: "
              + ", ".join(f"{p.name} {'found' if p.exists() else 'MISSING'}" for p in start), flush=True)
        good = ok and all(p.exists() for p in start)
        print("check PASS" if good else "check FAIL", flush=True)
        return 0 if good else 1
    if o.cmd == "digest":
        return digest()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return d3.train(ARM, o.seed, dev, d3.UPDATES)


if __name__ == "__main__":
    sys.exit(main())
