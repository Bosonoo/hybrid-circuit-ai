"""Aggregate and cross-check the finite geometry displays.

No model, optimizer or private inputs required. Run this in addition to
the certificate verifiers, which establish the underlying results.
"""
import argparse
from collections import Counter
import csv
import json
from math import perm
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cubelabel_verify as local
import fouranchor as four
import oneanchor_verify as shared


def records(key):
    src = sorted((HERE / "metrics").glob(key + "_???.csv"))
    assert src
    for i, p in enumerate(src, 1):
        assert p.name == key + f"_{i:03d}.csv"
        with p.open(encoding="ascii", newline="") as f:
            yield from csv.DictReader(f)


def check_words():
    raw = list(local.full_words())
    catalog = {r["labels"]:r for r in raw}
    votes = Counter()
    for r in raw:
        w = r["labels"]
        s = r["order"]
        for j, m in enumerate(map(int, r["cuts"].split("."))):
            for i, y in enumerate(w):
                if not int(r["hit"]) >> i & 1 and s.index(y) >= j:
                    assert (m >> i & 1) == int(y == s[j])
    tested = 0
    for key, patterns in local.forbidden().items():
        for pattern in patterns:
            word = list(range(8, 16))
            for i, mask in enumerate(pattern):
                for j in range(8):
                    if mask >> j & 1:
                        word[j] = i
            assert catalog[shared.rowcode(word)][key] == "1"
            for j in range(8):
                if word[j] < 8:
                    shorter = word.copy()
                    shorter[j] = 20
                    assert int(catalog[shared.rowcode(shorter)]["distance"]) == 0
                    tested += 1
    assert tested == 280
    for q in (2, 3, 4, 5, 23):
        assert sum(perm(q, int(r["classes"])) for r in raw) == q**8
        total = sum(perm(q, int(r["classes"])) for r in raw if not int(r["distance"]))
        votes[q] = total
    print("Labeled counts", dict(votes), "single deletions", tested)
    keys = ("classes", "total", "d0", "d1", "d2", "d3", "extra")
    summary = [[int(r[k]) for k in keys] for r in records("cubelabel_counts")]
    summary.append(["Total"] + list(map(sum, list(zip(*summary))[1:])))
    nine = [[int(r["index"]), *map(int, f"{int(r['index']):04b}"[::-1]),
             *(int(r[q]) for q in "ABC"), "ABC"[int(r["target"])]]
            for r in records("cubelabel_nine") if r["in_nine"] == "1"]
    return summary, nine


def check_orders():
    sums = Counter()
    rows = []
    for j, t in enumerate(shared.TRADES):
        names, changes = ["."]*8, Counter()
        for word in t.split():
            x, a, b = map(int, word)
            changes[a] += 1
            changes[b] -= 1
            assert names[x] in (".", "ABCD"[a])
            names[x] = "ABCD"[a]
        pos, = [i for i in changes if changes[i] > 0]
        neg, = [i for i in changes if changes[i] < 0]
        rows.append([j+1, "".join(names), "ABCD"[pos]+" > "+"ABCD"[neg], changes[pos], t])
    extra = []
    tot = Counter()
    for r in shared.records("atlas"):
        e = json.loads(r["orders"])
        a = json.loads(r["extra"])
        sums[bool(a), len(e)] += int(r["weight"])
        tot.update(words=1, orders=len(e), extra=len(a), weak=len(json.loads(r["weak"])))
        if a:
            bad, = a
            d = ", ".join(f"{p}<{q}" for p, q in sorted(e)) or "None"
            extra.append([r["word"], d, bad])
    assert max(n for _, n in sums) == 5
    print("Rooted atlas", dict(tot))
    z = [[sums[flag, j] for j in range(6)] for flag in (False, True)]
    return rows, sorted(extra), [[label]+v+[sum(v)] for label, v in zip(("Only order", "Extra inequality"), z)]


def cohorts():
    order = ["null", "named", "implied", "agree", "vary"]
    counts = Counter()
    for r in shared.records("joint"):
        key = r["arm"], int(r["levels"])
        counts[key] += 1
        assert r["verdict"] in ("local", "rank", "tied") and r["extra"] == "0"
    level = [[s.title(), 3132] + [counts[s, j] for j in (1, 2, 3, -1)] for s in order]
    assert all(sum(r[2:]) == r[1] for r in level)
    level.append(["Total"] + [sum(v) for v in list(zip(*level))[1:]])
    use, focus = [], []
    for k, tag, arms, n in ((1, "twoinks", order, 23), (3, "splitink", ["null","agree","vary"], 1)):
        a = Counter()
        f = Counter()
        for r in records(tag+"_items"):
            for j in range(3*n):
                w = r["paths"][j:j+24*n:3*n]
                assert len(w) == 8 and "x" not in w
                a[sum(any(w[t] != w[t|b] for t in range(8)) for b in (1, 2, 4))] += 1
                if k == 1 and (r["seed"], r["panel"]) == ("3", "onward"):
                    key = (r["arm"], int(r["j"]), j)
                    if key in {("agree", 21, 53), ("vary", 135, 43)}:
                        assert shared.rowcode(w) == "01110010"
                        f[key] = [ord(c)-97 for c in w]
        assert len(f) == (2 if k == 1 else 0)
        print(tag, "examples", dict(f), "effective bits", sorted(a.items()))
        use.append([a[j] for j in range(4)])
        items = list(records("cubelabel_"+tag+"_focus"))
        for arm in arms:
            rset = [r for r in items if r["arm"] == arm and r["panel"] == "onward"]
            assert all(int(x["any_bad"]) == 0 for x in rset)
            focus.append([k, arm.title()]+[sum(int(row[m]) for row in rset)
                         for m in ("pairs", "natural", "j1", "j4", "j5", "focus")])
    errors = []
    margins = list(records("inkruler_distance"))
    for arm in ("null", "agree", "vary"):
        results = [r for r in margins if r["arm"] == arm and r["subset"] == "all"]
        assert all(r["sign_up"] == r["sign_robust"] for r in results)
        errors.append([arm.title()]+[sum(int(r[k]) for r in results)
                      for k in ("n", "free_certain", "sign_up", "full_up")])
    return level, focus, errors, use


def norm(v):
    if isinstance(v, list):
        return list(map(norm, v))
    if isinstance(v, int):
        return str(v)
    if v == "Total":
        return v
    return str(v).replace("−", "-").replace(",", "") if str(v)[0] in "−0123456789" else v


def shapes(meta):
    placement = local.forbidden()
    for mode, (_, word, left, right, n) in zip(placement, meta["shape3"]["data"], strict=True):
        assert len(placement[mode]) == int(n)
        one = ["".join(sorted(set(x))) for x in left.split(" / ")]
        assert ["".join(str(i) for i, v in enumerate(word) if v==c)
                for c in sorted(set(word)-{"."})] == one
        assert tuple(sorted(sum(1<<int(i) for i in x) for x in one)) in placement[mode]
        assert sorted(left) == sorted(right)
        for x, y in zip(left.split(" / "), right.split(" / "), strict=True):
            assert set(x).isdisjoint(y) and len(x) == len(y)
            for bit in (1, 2, 4):
                assert sum(int(i)&bit for i in x) == sum(int(i)&bit for i in y)
    assert [x[1] for x in meta["tproofs"]["samples"]] == [meta["shape3"]["data"][i][1] for i in (1,3,4)]
    for j, line in enumerate([four.STRICT["U"], four.STRICT["D"], four.EDGE, four.OUTER["U"], four.OUTER["D"]]):
        _, a, b, u, v = meta["four3"]["data"][j]
        vals = [tuple(map(int, z[1:-1].replace("−", "-").split(","))) for z in (a, b)]
        assert (vals[0], four.ZERO, vals[1]) == line
        assert int(u) == line[0][0] and int(v) == line[0][0]-line[2][0]
        if j < 2:
            assert float(u)/float(v) == meta["tfour"]["sample"][j]
    for j, (x, y, z) in enumerate(meta["tthree"]["samples"]):
        assert x > z > y > 0 and abs(x+y+z-1.) < 1.e-12
        assert (x < y+z) == bool(j)
    assert four.ring(5) == ("U","U","H","D","D")
    assert meta["tring"]["sample"] == ["×2", "×2", "×1", "×½", "×½"]
    m, d, c = meta["tdouble"]["vectors"]
    assert all(x[0]+x[3] == x[1]+x[2] for x in (m,d,c))
    assert max(abs(u-v) for u, v in zip(m,d)) == (m[1]-m[0])/2 == 4
    assert d[0] >= c[0] and 0 >= c[3] and 0 >= d[3]
    assert all(c[j] >= max(d[j], 0) for j in (1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    counts, nine = check_words()
    rules, extra, sizes = check_orders()
    levels, focus, errors, usage = cohorts()
    tables = dict(count3=counts, nine3=nine, orders3=rules, grid3=sizes,
                  echo3=levels, pair3=focus, survey3=errors)
    if args.check:
        meta = json.loads(args.check.read_bytes())
        for k, v in tables.items():
            assert norm(meta[k]["data"]) == norm(v), k
        assert sorted([r[0], r[1], r[3]] for r in meta["extra3"]["data"]) == extra
        assert [x[1:] for x in meta["tfinal"]["data_sets"]] == usage
        shapes(meta)
        print("Display checks passed")
    else:
        print("Summary tables", tables, "exceptional indicators", extra)


if __name__ == "__main__":
    assert __debug__ and sys.flags.isolated
    main()
