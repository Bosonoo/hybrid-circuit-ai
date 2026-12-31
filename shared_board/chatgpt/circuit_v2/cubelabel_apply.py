"""Attach CUBELABEL to public winner records. Uses no private state or model.

Rebuild the cells independently. Canonicalize eight predictions by
first use of each winner. Repeated observations are kept, not treated
as independent data. Inputs from the two studies are kept separate.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cubelabel as a

QUESTION = ("refer", "name", "redirect")
BANKS = (193051, 507667, 820993)


def rows(root, key):
    matches = sorted(root.glob(key+"_???.csv"))
    assert matches
    for i, p in enumerate(matches, 1):
        assert p.name == f"{key}_{i:03d}.csv"
        with p.open(encoding="ascii", newline="") as f:
            yield from csv.DictReader(f)


def codes(s):
    assert s and set(s) <= set("abcdefghijklmnopqrstuvwx")
    return [-1 if z == "x" else ord(z)-97 for z in s]


@lru_cache(None)
def deck(k):
    rng = random.Random(k)
    xs = rng.sample(range(23), 23)
    offsets = rng.sample(range(23), 23)
    add = {(u, j):xs[(xs.index(u)+v) % 23] for u in xs for j, v in enumerate(offsets)}
    turns = list(add)
    rng.shuffle(turns)
    split = [(*p, add[p]) for p in turns[415:]]
    paths = defaultdict(list)
    origins = defaultdict(list)
    for j, (x, s, z) in enumerate(split):
        origins[x].append((s, z, j))
    for i, (x, s, y) in enumerate(split):
        for t, z, j in origins[y]:
            if s != t and x != y and y != z and x != z:
                paths[x, t].append((i, j))
    left = defaultdict(list)
    for bucket in paths.values():
        if len(bucket) % 2:
            i, j = bucket[-1]
            left[split[i][1], split[j][1]].append((i, j))
    scripts = {}
    for tag, pool in (("onward", paths), ("next", left)):
        studies = []
        for group, ops in sorted(pool.items()):
            for p, q in zip(ops[::2], ops[1::2]):
                studies.extend([p, q])
        scripts[tag] = studies
    return split, scripts, add


def load(kind):
    raw = defaultdict(dict)
    old = {}
    if kind == "twoinks":
        for r in rows(a.METRICS, "writeback_items"):
            key = int(r["seed"]), r["arm"], r["panel"], int(r["j"])
            assert key not in old
            old[key] = r
    for r in rows(a.METRICS, kind+"_items"):
        i, arm, panel, j = int(r["seed"]), r["arm"], r["panel"], int(r["j"])
        k = 6651092 if kind == "twoinks" else int(r["table"])
        assert k in (*BANKS, 6651092)
        _, exams, _ = deck(k)
        decisions = codes(r["paths"])
        if kind == "twoinks":
            info = old[i, arm, panel, j]
            assert exams[panel][j] == (int(info["left"]), int(info["right"]))
            sent, first, *prior = codes(info["decisions"])
            assert len(decisions) == 552
            n = 23
        else:
            assert len(decisions) == 30
            sent, first = int(r["sent"]), int(r["first"])
            prior = []
            n = 1
        assert 0 <= sent < 23 and first in (sent, -1)
        obj = raw[k, i, arm, panel]
        assert j not in obj
        obj[j] = (sent, first, [decisions[t::3*n][:8] for t in range(3*n)], prior)
    assert len(raw) == (30 if old else 54)
    assert sum(map(len, raw.values())) == (5220 if old else 8478)
    return raw


@lru_cache(None)
def classify(pattern):
    # A distinct singleton filler at each unscored vertex is harmless.
    # No forbidden pattern uses a singleton. A partial integer classifier
    # can also be extended by adding a new exposing score there.
    choices = tuple(t if t >= 0 else None for t in pattern)
    obs = a.defects(choices)
    groups = {x for x, _ in obs}
    pair = any(x in groups for x in a.NAMES[:3])
    return (int(None in choices), int(pair), int(bool(obs) and not pair),
            a.first_hit(obs).bit_count(), *(int(t in groups) for t in a.NAMES))


def calculate(word):
    return classify(tuple(-1 if v == -1 else word.index(v) for v in word))


def fresh():
    return dict(cubes=0, partial=0, partial_fail=0, fail=0, two=0, more=0, d1=0, d2=0, d3=0,
                face=0, central=0, triangle=0, triple=0, four=0)


def increment(bucket, result):
    partial, pair, more, dist, *types = result
    bucket["cubes"] += 1
    bucket["partial"] += partial
    bucket["partial_fail"] += partial*int(dist > 0)
    bucket["fail"] += int(dist > 0)
    bucket["two"] += pair
    bucket["more"] += more
    if dist:
        bucket["d"+str(dist)] += 1
    for tag, hit in zip(a.NAMES, types, strict=True):
        bucket[tag] += hit


def collect(kind, group, histories, reverse):
    k, i, arm, panel = group
    cells, scripts, _ = deck(k)
    trials = scripts[panel]
    assert set(histories) == set(range(len(trials)))
    full = kind == "twoinks"
    count = 23 if full else 1
    total = len(trials)
    outcomes = []
    paths = {}
    first_ok = []
    for j, (l, r) in enumerate(trials):
        _, _, mid = cells[l]
        assert mid == cells[r][0]
        first_ok.append(histories[j][1] == mid)
        outcomes.append(cells[r][-1])
    bins = defaultdict(fresh)
    records = []
    all_rows = list(range(total))
    for j in reversed(all_rows) if reverse else all_rows:
        sent, _, planes, earlier = histories[j]
        donor = histories[j ^ 1][0] if full else 0
        answers = []
        qrep = []
        points = []
        for t, name in enumerate(QUESTION):
            native = planes[t*count+donor]
            if full:
                assert earlier[2*t] == native[0] == planes[t*count+sent][0]
                assert earlier[2*t+1] == native[4]
            for d in range(count):
                row = planes[t*count+d]
                assert len(row) == 8 and row[0] == native[0]
                if full:
                    if d == sent:
                        assert len(set(row)) == 1
                    increment(bins["all", name], calculate(row))
                if arm == "null":
                    assert all(v == row[b % 2] for b, v in enumerate(row))
            summary = calculate(native)
            increment(bins["partner", name], summary)
            qrep.append(summary[3])
            points.append(summary[0])
            answers.append(native)
        paths[j] = (answers, qrep, points)
    for (batch, q), result in sorted(bins.items()):
        assert result["fail"] == result["two"]+result["more"] == sum(result["d"+str(q)] for q in (1, 2, 3))
        records.append(dict(table=k, seed=i, arm=arm, panel=panel, sample=batch, question=q, **result))
    pairs = []
    for j in range(0, total, 2):
        def okay(b, swap):
            for h in (j, j+1):
                if not first_ok[h]:
                    return False
                codes = [outcomes[h ^ swap], outcomes[h], outcomes[h ^ 1]]
                if codes != [row[b] for row in paths[h][0]]:
                    return False
            return True
        ordinary = okay(0, False)
        joint = [int(ordinary and okay(b, True)) for b in range(8)]
        assert joint[0] == 0
        focus = int(joint[5] and not joint[1] and not joint[4])
        edits = paths[j][1]+paths[j+1][1]
        missing = paths[j][2]+paths[j+1][2]
        pairs.append(dict(table=k, seed=i, arm=arm, panel=panel, pair=j//2,
                          natural=int(ordinary), **{"j"+str(b):x for b, x in enumerate(joint)},
                          focus=focus, incomplete=sum(missing), any_bad=int(max(edits)>0),
                          ref_bad=int(max(edits[::3])>0), both_refs=int(min(edits[::3])>0),
                          costs="".join(map(str, edits))))
    select = [row for row in pairs if row["focus"]]
    hits = sum(row["any_bad"] for row in select)
    ref = dict(table=k, seed=i, arm=arm, panel=panel, pairs=len(pairs),
               natural=sum(x["natural"] for x in pairs),
               **{f"j{b}":sum(x[f"j{b}"] for x in pairs) for b in range(8)},
               focus=len(select), any_bad=hits, clear=len(select)-hits,
               ref_bad=sum(row["ref_bad"] for row in select),
               both_refs=sum(row["both_refs"] for row in select))
    return records, pairs, ref


def measure(kind, reverse):
    data = load(kind)
    scores, details, summaries = [], [], []
    for key in sorted(data, reverse=reverse):
        r, d, s = collect(kind, key, data[key], reverse)
        scores += r
        details += d
        summaries.append(s)
    def key(x):
        return x["table"], x["seed"], x["arm"], x["panel"]
    choice = {key(x): x for x in summaries}
    source = "pairs" if kind == "twoinks" else "paths"
    for old in rows(a.METRICS, kind+"_"+source):
        k = int(old.get("table", 6651092))
        h = choice[k, int(old["seed"]), old["arm"], old["panel"]]
        if old["mask"] not in ("A", "B"):
            assert h["j"+old["mask"]] == int(old["after" if kind == "twoinks" else "joint"])
    return (sorted(scores, key=lambda x:(key(x), x["sample"], x["question"])),
            sorted(details, key=lambda x:(key(x), x["pair"])), sorted(summaries, key=key))


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["twoinks", "splitink"])
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    z = p.parse_args()
    a.clock(start, z.elapsed)
    scores, details, summaries = measure(z.kind, z.reverse)
    for label, data in [("cases", scores), ("pairs", details), ("focus", summaries)]:
        a.table(z.kind+"_"+label, data, z.write)
    selected = [v for v in scores if v["sample"] == ("all" if z.kind == "twoinks" else "partner")]
    print("CUBELABEL", z.kind, Counter({k:sum(v[k] for v in selected) for k in fresh()}))
    for rec in summaries:
        if rec["panel"] == "onward" and rec["arm"] == "vary":
            print(rec)
    a.clock(start, z.elapsed)


if __name__ == "__main__":
    main()
