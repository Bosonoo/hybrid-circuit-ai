"""SOURCEHULL. Replay exact bounds on the 144 original pairs of word sets.

The verification route uses just Python and the supplied public CSV files.
Generator verification additionally needs the open reader environment.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path
import argparse
import os
import re
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heavyrows import read
from rowload import csv_file
from sourcehull import bound


def setup():
    if os.name == "nt":
        import ctypes as c
        w = c.WinDLL("kernel32", use_last_error=True)
        w.GetCurrentProcess.restype = c.c_void_p
        w.SetPriorityClass.argtypes = (c.c_void_p, c.c_ulong)
        assert w.SetPriorityClass(w.GetCurrentProcess(), 0x4000)


def pack(words):
    return "w"+".".join("".join(chr(97+i) for i in w) for w in sorted(set(words)))


def unpack(s):
    assert s.startswith("w")
    words = [tuple(ord(k)-97 for k in w) for w in s[1:].split(".")]
    assert pack(words) == s
    return words


def generate():
    import numpy as np
    import polywrite as pw
    from rowload_exam import deck, fit, targets
    fit.setup()
    rows = deck("delay")
    gold = targets(rows)[1].numpy()
    glyphs = fit.glyphs(rows).numpy()
    checked, output = {}, []
    for idx, r in enumerate(rows):
        target = r["answer"]+"#"
        sets = []
        for side in (0, 1):
            seq = [w.lower()[:6].ljust(7, "#")[:len(target)]
                   for w in re.findall("[A-Za-z]+", r["texts"][side])]
            vector = [[int(k == w[j])-int(w[j] == t)
                       for j, t in enumerate(target) for k in "abcdefghijklmnopqrstuvwxyz#" if k != t]
                      for w in seq]
            actual = pw.harms(glyphs[idx, side, :len(seq), -192:], gold[idx])
            assert np.array_equal(np.asarray(vector)*pw.G, actual)
            assert 1 <= len(seq) <= 18
            sets.append(seq)
        old, new = sets
        assert target in old
        role = r["role"] ^ r["side"] if r["role"] < 2 else 2
        key = r["pair"], role
        assert checked.setdefault(key, (target, sorted(old), new)) == (target, sorted(old), new)
        if not r["side"]:
            marks = [{t: 0} for t in target]

            def encode(seq):
                return pack(tuple(m.setdefault(v, len(m)) for m, v in zip(marks, w)) for w in seq)
            # First the new words in their original order (WORDCOVER codes).
            current = encode(new)
            previous = encode(sorted(old))
            assert all(len(m) <= 26 for m in marks)
            output.append(dict(pair=key[0], role=key[1], previous=previous, current=current))
    assert len(output) == len(checked) == 144 and len(rows) == 288
    return output


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--generator", action="store_true")
    args = cli.parse_args()
    setup()
    start = time.monotonic()

    def check():
        if time.monotonic()-start > 3500:
            raise RuntimeError("per-pass time budget")
    space = lambda: shutil.disk_usage(HERE).free > 17*2**30 + 200*2**20
    if args.write:
        assert space()
    if args.generator:
        csv_file(generate(), HERE/"metrics/sourcehull_inputs_001.csv", args.write)
        print("checked generated inputs", flush=True)
    joint = read("sourcehull_inputs")
    base = read("wordcover_dictionary")
    assert len(joint) == len(base) == 144
    grouped = defaultdict(list)
    for r in read("coattain_trials"):
        role, side = int(r["role"]), int(r["side"])
        key = int(r["pair"]), role ^ side if role < 2 else 2
        grouped[key].append(F(r["adapt"])/F(r["fixed"]))
    results = []
    for j in (range(143,-1,-1) if args.reverse else range(144)):
        check()
        if args.write:
            assert space()
        r, b = joint[j], base[j]
        assert r["pair"] == b["pair"] and r["role"] == b["role"] and r["current"] == b["codes"]
        key = int(r["pair"]), int(r["role"])
        assert key == (j//3,j%3)
        trial = grouped.pop(key)
        old, new = unpack(r["previous"]), unpack(r["current"])
        stats = bound(old, new, check=check, reverse=args.reverse)
        factor = stats["factor"]
        above = 0 if factor == "inf" else sum(v > F(factor) for v in trial)
        results.append(dict(pair=key[0], role=key[1], **stats, n=len(trial),
                            strict=sum(v>1 for v in trial), largest=str(max(trial)), above=above))
        if len(results) % 12 == 0:
            print("evaluated",len(results),round(time.monotonic()-start,3),flush=True)
    results.sort(key=lambda r: (r["pair"], r["role"]))
    assert not grouped and sum(r["n"] for r in results) == 1691
    counts = Counter(r["factor"] for r in results)
    overview = dict(pairs=144, one=counts["1"], finite=144-counts["inf"],
                    infinite=counts["inf"], above_one=144-counts["1"],
                    violations=sum(r["above"] for r in results))
    check()
    csv_file(results, HERE/"metrics/sourcehull_costs_001.csv", args.write)
    csv_file([overview], HERE/"metrics/sourcehull_summary_001.csv", args.write)
    print(overview, sorted(counts.items()), round(time.monotonic()-start,3), flush=True)


if __name__ == "__main__":
    main()
