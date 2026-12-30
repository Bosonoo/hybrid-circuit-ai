"""WORDCOVER. Compare a categorical covering rule with an exact signed LP.

A word is a tuple of integers, one per required position. Zero represents
the target character, and positive codes are alternatives local to a slot.
The classes of alternatives can differ from position to position.
"""
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import argparse
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from coattain import solve
from heavyrows import read
from rowload import csv_file


def price2(matrix):
    """Exact maximum on one- and two-coordinate supports.

    After normalising the first weight to one, distinct affine projections
    cross only at 0, .5, 1 or 2 for entries in {-1, 0, 1}. Include the zero
    function. A positive-over-zero ray implies infinity (represented by None).
    Each other interval has monotone or constant linear-fractional price.
    """
    lines = sorted(set(matrix))
    value = F(1)
    for a, b in combinations(lines, 2):
        for s, t in ((2, 1), (1, 1), (1, 2)):
            top = s*max(a)+t*max(b)
            if top <= 0:
                continue
            bottom = max(s*x+t*y for x, y in zip(a, b))
            if bottom <= 0:
                return None
            value = max(value, F(top, bottom))
    return value


def evaluate(words, rivals=26, rows=32):
    words = sorted(set(words))
    positions = range(len(words[0]))
    assert all(len(w) == len(positions) for w in words)
    assert all(0 <= x <= rivals for w in words for x in w)
    variance = [j for j in positions if any(w[j] for w in words)]
    stable = [j for j in positions if j not in variance]
    assert variance and rows >= max(3, len(variance), len(words))
    clean = [w for w in words if all(w[j] for j in variance)]
    harmful = sorted({(j, w[j]) for w in words for j in variance if w[j]})
    unavailable = [(j, k) for j, k in harmful if not any(w[j] == k for w in clean)]
    absent = {}
    for j in variance:
        gaps = set(range(1, rivals+1))-{w[j] for w in words}
        if not gaps:
            raise ValueError("slot lacks an unused rival")
        absent[j] = min(gaps)
    coord = [(j, k) for j in positions for k in range(1, rivals+1)]
    harms = {t: tuple(int(w[t[0]] == t[1])-int(w[t[0]] == 0) for w in words) for t in coord}
    matrix = tuple(harms.values())
    heights = tuple(map(max, matrix))
    ray = None
    if unavailable:
        kind = "missing"
        j, k = unavailable[0]
        ray = [(j, k)]+[(i, absent[i]) for i in variance if j != i]
    elif stable and len(harmful) > len(variance):
        kind = "constant"
        many = [x for x in combinations(harmful, 2) if x[0][0] == x[1][0]]
        ray = list(many[0])+[(stable[0], 1)]
    elif stable:
        kind, value = "attained", F(1)
        assert tuple(max(line) for line in matrix) in zip(*matrix)
    else:
        kind = "cover"
        cover = tuple(tuple(int(w[j] == k) for w in clean) for j, k in harmful)
        value = solve(cover, 1, (1,)*len(cover))[0]
    # Compare against the signed LP, independently of the coverage reduction.
    if ray is not None:
        assert len(ray) <= rows and sum(max(harms[z]) for z in ray) > 0
        assert max(map(sum, zip(*(harms[z] for z in ray)))) <= 0
        value = None
    try:
        test, cert, _ = solve(matrix, 1, heights)
        assert sum(v > 0 for v in cert[0]) <= rows
    except ValueError as err:
        if "unbounded" not in str(err):
            raise
        test = None
    assert test == value
    pair = price2(matrix)
    assert value is None or (pair is not None and pair <= value)

    def display(v):
        return "inf" if v is None else str(v)
    return dict(length=len(positions), varying=len(variance), occupied=len(harmful),
                words=len(words), clean=len(clean), missing=len(unavailable), reason=kind,
                two=display(pair), factor=display(value),
                stamp=sha256(repr(words).encode("ascii")).hexdigest())


def reencode():
    """Require the reference training environment for this optional audit."""
    import re
    import numpy as np
    import polywrite as pw
    from rowload_exam import deck, fit, targets

    fit.setup()
    data = deck("delay")
    glyphs = fit.glyphs(data).numpy()
    gold = targets(data)[1].numpy()
    output = []
    grouped = {}
    unique = set()
    for idx, r in enumerate(data):
        y = r["answer"]
        unique.add(y)
        code = tuple(y+"#")
        seq = [w.lower()[:6].ljust(7, "#")[:len(code)]
               for w in re.findall("[A-Za-z]+", r["texts"][1])]
        vector = [[int(k == w[j])-int(w[j] == t)
                   for j, t in enumerate(code) for k in "abcdefghijklmnopqrstuvwxyz#" if k != t]
                  for w in seq]
        assert np.array_equal(np.asarray(vector)*pw.G,
                              pw.harms(glyphs[idx, 1, :len(seq), -192:], gold[idx]))
        marks = [{t: 0} for t in code]
        words = [tuple(m.setdefault(v, len(m)) for m, v in zip(marks, word)) for word in seq]
        assert len(seq) <= 18
        key = (r["pair"], r["role"] ^ r["side"] if r["role"] < 2 else 2)
        record = "w"+".".join("".join(chr(97+i) for i in w) for w in sorted(set(words)))
        assert grouped.setdefault(key, record) == record
        if not r["side"]:
            output.append(dict(pair=key[0], role=key[1], codes=record))
    assert len(data) == 288 and len(output) == len(grouped) == len(unique) == 144
    return output


def run():
    exact = read("coattain_trials")
    by_id = defaultdict(list)
    for z in exact:
        role = int(z["role"])
        k = (int(z["pair"]), role ^ int(z["side"]) if role < 2 else 2)
        by_id[k].append(z)
    assert len(exact) == 1691
    out = []
    for row in read("wordcover_dictionary"):
        key = int(row["pair"]), int(row["role"])
        assert row["codes"].startswith("w")
        words = [tuple(ord(k)-97 for k in w) for w in row["codes"][1:].split(".")]
        v = evaluate(words)
        trials = by_id.pop(key)
        gain, ratio = [], []
        for r in trials:
            a, f = F(r["adapt"]), F(r["fixed"])
            gain.append(a-f)
            ratio.append(a/f)
            if v["factor"] != "inf":
                assert a <= f*F(v["factor"])
            if v["two"] != "inf":
                assert int(r["support"]) <= 2 and a <= f*F(v["two"])
        out.append(dict(pair=key[0], role=key[1], **v, n=len(trials),
                        strict=sum(v > 0 for v in gain),
                        material=sum(v >= F(1, 100) for v in gain),
                        largest=str(max(ratio))))
    assert not by_id and len(out) == 144
    return out


def main():
    import shutil
    import time
    if not __debug__:
        raise RuntimeError("Require assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generator", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    start = time.monotonic()
    if args.write:
        assert shutil.disk_usage(HERE).free >= 17*2**30+30*2**20
    if args.generator:
        csv_file(reencode(), HERE/"metrics/wordcover_dictionary_001.csv", args.write)
    rows = run()
    csv_file(rows, HERE/"metrics/wordcover_prices_001.csv", args.write)
    from collections import Counter
    print(Counter((v["reason"], v["two"], v["factor"]) for v in rows))
    print("Seconds", time.monotonic()-start)
    assert time.monotonic()-start < 1200


if __name__ == "__main__":
    main()
