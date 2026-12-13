"""D3c: told facts practised with fresh made-up values (13 December 2026).
Pass marks and predictions, written before this script ran: pass_marks_d3c_fresh_values.txt.

d3_facts.py is imported unchanged (data, schedule, tests, starting networks: H seeds 1-3 after the 12-turn stage,
1,000 updates). One change: a practice value is a fresh made-up word 70% of the time, built as D3's made-up words are
(two or three syllables and an ending), never a word in the text, a pool value or one of the 100 made-up test words, so
values cannot be recalled from practice and must be copied. Tests are D3's, unchanged. Results go to
results/d3c_fresh_values/ and the networks to the work folder under their own name.

usage (from lane_bench/):
  python -I -B -u d3c_fresh_values.py check
  python -I -B -u d3c_fresh_values.py run --seed 1
  python -I -B -u d3c_fresh_values.py digest
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d3_facts as d3  # noqa: E402
import remember as rm  # noqa: E402

OUT = HERE / "results" / "d3c_fresh_values"
D3_OUT = HERE / "results" / "d3_facts"
FRESH_SHARE = 0.7
PRED = dict(FT1=20, FT2=20, FT3=25, FT4=5, FT5=60, FT6=70, D3c1=55)
Base = d3.Facts


class FreshFacts(Base):
    """D3's Facts, except that practice values are fresh made-up words FRESH_SHARE of the time."""

    def __init__(self, vocab, seed=0):
        super().__init__(vocab, seed)
        self.text_words = set(re.findall(r"[a-z']+", d3.load_text(rm.TEXT).lower()))
        self.test_made = set(self.made)
        self.pool_words = {w.lower() for pool in d3.POOLS.values() for w in pool}
        self.vchars = set(vocab.chars)

    def fresh(self, rng):
        for _ in range(200):
            w = "".join(d3.SYL[int(rng.integers(len(d3.SYL)))] for _ in range(int(rng.integers(2, 4))))
            w += d3.ENDS[int(rng.integers(len(d3.ENDS)))]
            if (len(w) >= 4 and w not in self.text_words and w not in self.test_made and w not in self.pool_words
                    and all(c in self.vchars for c in d3.upper_first(w))):
                return w
        raise RuntimeError("no fresh word found")

    def value(self, rng, slot, which, avoid=None):
        if which == "practice" and rng.random() < FRESH_SHARE:
            pool = d3.SLOTS[slot]["pool"]
            for _ in range(50):
                v = self.fresh(rng)
                if pool in ("names", "towns"):
                    v = d3.upper_first(v)
                if v != avoid:
                    return v
        return super().value(rng, slot, which, avoid)


def patch():
    d3.Facts = FreshFacts                                        # d3.train and d3.check look these up at call time
    d3.OUT = OUT
    d3.ckpt = lambda arm, s: rm.WORK / f"d3c_fresh_values_{arm}_s{s}.pt"


def check():
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    F = FreshFacts(vocab)
    rng = np.random.default_rng(11)
    vals = [F.value(rng, s % 8, "practice") for s in range(4000)]
    fresh = [v for v in vals if v.lower() not in {w.lower() for p in F.split.values() for w in p["practice"]}]
    share = len(fresh) / len(vals)
    leak = {v.lower() for v in fresh} & (F.test_made | {w.lower() for p in F.split.values() for w in p["held"]})
    other = [v for v in fresh if (np.asarray(vocab.encode(v)) == vocab.other).any()]
    ok1 = 0.65 <= share <= 0.75 and not leak and not other
    print(f"{'ok  ' if ok1 else 'FAIL'} 1. practice values: {100 * share:.1f}% fresh (aim 70%), none a test value, all "
          f"spelled in the networks' symbols (e.g. {', '.join(fresh[:6])}; repeats among fresh: "
          f"{len(fresh) - len(set(fresh))})", flush=True)
    t = [F.value(np.random.default_rng(5), s, "held") for s in range(8)]
    t2 = [Base.value(F, np.random.default_rng(5), s, "held") for s in range(8)]
    ok2 = t == t2
    print(f"{'ok  ' if ok2 else 'FAIL'} 2. test values are D3's ({t[:4]})", flush=True)
    runs = [F.fact_turns(np.random.default_rng(i)) for i in range(3)]
    print("   e.g. " + " | ".join(q + " -> " + a for q, a in runs[0]), flush=True)
    ok = ok1 and ok2
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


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
    L = ["D3c: TOLD FACTS PRACTISED WITH FRESH MADE-UP VALUES (d3c_fresh_values.py; pass_marks_d3c_fresh_values.txt). "
         "H from the 12-turn networks; d3_facts.py unchanged except that 70% of practice values are fresh made-up "
         "words. 1,000 updates, as D3. 512 held-out cases a test.",
         f"{'run':10s} {'seed':>4s} | {'FT1 d0':>7s} {'d1':>6s} {'d2':>6s} | {'made d0':>7s} {'d1':>6s} {'d2':>6s} | "
         f"{'FT2 new':>7s} {'old':>5s} | {'FT3':>6s} | {'FT4 idk':>7s} {'invent':>7s} | {'FT6':>6s} | {'bits':>6s} "
         f"{'rest%':>6s} {'T1%':>6s}"]

    def line(name, seed, fx, od):
        return (f"{name:10s} {seed!s:>4s} | {fx['FT1_held_d0']:7.1f} {fx['FT1_held_d1']:6.1f} {fx['FT1_held_d2']:6.1f} | "
                f"{fx['FT1_made_d0']:7.1f} {fx['FT1_made_d1']:6.1f} {fx['FT1_made_d2']:6.1f} | {fx['FT2_newest']:7.1f} "
                f"{fx['FT2_old']:5.1f} | {fx['FT3_kept']:6.1f} | {fx['FT4_dont_know']:7.1f} {fx['FT4_invented']:7.1f} | "
                f"{fx['FT6_after_restart']:6.1f} | {od['held_out_bits']:6.3f} {od['names_subject_from_rest']:6.1f} "
                f"{od['follow_up_names_subject']:6.1f}")
    marks = {k: [] for k in PRED}
    for seed in sorted(rows):
        r = rows[seed]
        fx, od, bo = r["facts"], r["old"], r["base_old"]
        if seed in ref:
            L.append(line("D3", seed, ref[seed]["facts"], ref[seed]["old"]))
        L.append(line("D3c", seed, fx, od))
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
            marks["D3c1"].append(ft1_mean(fx) >= ft1_mean(ref[seed]["facts"]) + 10.0)
    for k in PRED:
        got = marks[k]
        res = "PASS" if got and all(got) else ("FAIL" if got else "not run")
        L.append(f"{k}: {res} {got} (prediction {PRED[k]}%)")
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
        return check()
    if o.cmd == "digest":
        return digest()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return d3.train("H", o.seed, dev, d3.UPDATES)


if __name__ == "__main__":
    sys.exit(main())
