"""Verify the finite part of CUBELABEL without importing either constructor.

Python integers only. Test actual affine scores or a negative witness.
Coverage does not require trusting a numerical solver, classifier training,
a stored symmetry partition, a threshold-function count or a bound on
integer weights sufficient in general.
"""
from pathlib import Path
from itertools import permutations, product, combinations
from collections import Counter
from functools import lru_cache
from math import comb
import csv
import argparse
import sys
import time


def records(key):
    folder = Path(__file__).resolve().parent / "metrics"
    distinct = sorted(folder.glob("cubelabel_"+key+"_*.csv"))
    assert distinct and all(p.name == f"cubelabel_{key}_{j+1:03d}.csv" for j, p in enumerate(distinct))
    for p in distinct:
        with p.open("r", encoding="ascii", newline="") as stream:
            for row in csv.DictReader(stream):
                assert None not in row.values() and None not in row
                yield row


def coordinate(vertex, d):
    return [1] + [2*(vertex//2**i % 2)-1 for i in range(d)]


def total(scores, vertex):
    return sum(a*b for a, b in zip(scores, coordinate(vertex, len(scores)-1), strict=True))


def cuts(d):
    bank = {}
    for r in records(f"cuts{d}"):
        mask = int(r["mask"])
        assert mask not in bank
        line = [int(r[f"w{j}"]) for j in range(d+1)]
        assert max(map(abs, line)) <= (2 if d == 3 else 4)
        users = [total(line, i) for i in range(2**d)]
        assert 0 not in users
        assert sum(2**j for j, v in enumerate(users) if v > 0) == mask
        bank[mask] = line
    return bank


@lru_cache(None)
def automorphisms(d):
    # A choice of image for zero, followed by the directions from that image.
    out = set()
    for p in range(2**d):
        for deltas in permutations([2**j for j in range(d)]):
            current = (p,)
            for shift in deltas:
                current += tuple(x ^ shift for x in current)
            assert sorted(current) == list(range(2**d))
            out.add(current)
    assert len(out) == (48 if d == 3 else 384)
    return sorted(out)


def forbidden():
    # Each entry is a collection of (winners, replacement) bags.
    patterns = dict(
        face=[("03", "12"), ("12", "03")],
        central=[("07", "16"), ("16", "07")],
        triangle=[("007", "124"), ("124", "007")],
        triple=[("27", "36"), ("34", "25"), ("56", "47")],
        four=[("05", "14"), ("12", "03"), ("36", "27"), ("47", "56")],
    )
    archive = {}
    for key, pairs in patterns.items():
        assert sorted("".join(p for p, _ in pairs)) == sorted("".join(q for _, q in pairs))
        def aggregate(s):
            return [sum(z) for z in zip(*(coordinate(int(t), 3) for t in s))]
        for won, other in pairs:
            assert set(won).isdisjoint(other) and aggregate(won) == aggregate(other)
        placements = set()
        for group in automorphisms(3):
            sets = tuple(sorted(sum({2**group[int(x)] for x in won}) for won, _ in pairs))
            assert sum(i.bit_count() for i in sets) == sum(sets).bit_count()
            placements.add(sets)
        archive[key] = placements
    assert [len(rows) for rows in archive.values()] == [6, 6, 8, 24, 6]
    return archive


def blocks(word):
    return {c: sum(2**i for i, z in enumerate(word) if z == c) for c in set(word)}


def ordercode(word):
    return "".join(dict.fromkeys(word)) == "01234567"[:len(set(word))]


def full_words():
    seen = set()
    for r in records("partitions"):
        word = r["labels"]
        assert len(word) == 8 and ordercode(word) and word not in seen
        seen.add(word)
        yield r
    bell = [1]
    for j in range(8):
        bell.append(sum(comb(j, i)*bell[i] for i in range(j+1)))
    assert len(seen) == bell[8] == 4140


def realizable(r, bank):
    z = r["labels"]
    hits = int(r["hit"])
    points = [j for j in range(8) if not (hits >> j) & 1]
    order = r["order"]
    masks = list(map(int, r["cuts"].split(".")))
    assert len(order) == len(set(order)) == len(masks)
    assert set(order) == {z[j] for j in points}
    # Sign tests encode a priority order. Construct one actual simultaneous
    # affine classifier. Each following score has at most 8/9 of the
    # preceding scale in absolute value, at any point.
    scores = {owner: [x*9**(len(order)-h-1) for x in bank[m]]
              for h, (owner, m) in enumerate(zip(order, masks, strict=True))}
    for j in points:
        assert all(total(scores[z[j]], j) > total(scores[x], j) for x in scores if z[j] != x)
    return hits


def verify_three():
    bank = cuts(3)
    bad = forbidden()
    dist, hard, minimal = Counter(), Counter(), Counter()
    for r in full_words():
        word = r["labels"]
        k = len(set(word))
        assert k == int(r["classes"])
        columns = blocks(word)
        copies = []
        for key, positions in bad.items():
            found = []
            for pattern in positions:
                tags = [word[p.bit_length()-1] for p in pattern]
                if len(set(tags)) == len(tags) and all((columns[t] & p) == p
                                                       for t, p in zip(tags, pattern)):
                    found.append(sum(pattern))
            assert len(found) == int(r[key])
            copies.extend(found)
        cover = realizable(r, bank)
        cost = int(r["distance"])
        assert all(x & cover for x in copies)
        assert 0 <= cover < 256 and cost == cover.bit_count()
        if cost:
            for smaller in combinations(range(8), cost-1):
                m = sum(1 << v for v in smaller)
                assert any(not (x & m) for x in copies)
        if cost >= 3:
            assert cost == 3 and word == "01233210"
        dist[k, cost] += 1
        if not any(int(r[q]) for q in ("face", "central", "triangle")):
            hard[k] += int(bool(cost))
        for key in bad:
            if int(r[key]) and len(copies) == 1:
                minimal[key] += 1
    assert set(minimal) == set(bad)
    rows = list(records("counts"))
    assert len(rows) == 8
    for k, r in enumerate(rows, 1):
        assert k == int(r["classes"]) and int(r["extra"]) == hard[k]
        assert all(int(r["d"+str(j)]) == dist[k, j] for j in range(4))
        assert sum(dist[k, j] for j in range(4)) == int(r["total"])
        assert dist[k, 0] + hard[k] == int(r["two_colour_clear"])
    print("corrections", [sum(dist[k, j] for k in range(1, 9)) for j in range(4)],
          "missed by pairs", sum(hard.values()))


def truth(s):
    return tuple(int(x, 16) for x in s)


def witness(r):
    pts = truth(r["points"])
    labels = tuple(int(x) for x in r["labels"])
    assert len(pts) == len(labels) == 8
    x, y = (tuple(map(int, r[key].split("."))) for key in ("a", "b"))
    z = tuple(-a-b for a, b in zip(x, y, strict=True))
    M = (x, y, z)
    assert len(z) == 8 and int(r["classes"]) == sum(any(t) for t in M) > 1
    assert max(sum(i for i in v if i > 0) for v in M) == int(r["mass"])
    for row in M:
        for j in range(5):
            assert sum(coeff*coordinate(v, 4)[j] for coeff, v in zip(row, pts)) == 0
    for i, col in enumerate(zip(*M)):
        assert sum(col) == 0 and all(d <= 0 for j, d in enumerate(col) if j != labels[i])
    assert any(min(row) < 0 for row in M)


def verify_four():
    bank = cuts(4)
    triples, pending = set(), {}
    for r in full_words():
        g = blocks(r["labels"])
        if len(g) == 3 and all(d.bit_count() >= 2 for d in g.values()):
            ordered = sorted(g.values(), key=lambda x:(x.bit_count(), x & -x))
            triples.add(tuple(ordered))
    assert len(triples) == 490
    for r in records("trades"):
        witness(r)
        key = (truth(r["points"]), tuple(blocks(r["labels"])[str(j)] for j in range(3)))
        assert key not in pending
        pending[key] = int(r["classes"])
    covered = set()
    freq = Counter()
    for r in records("orbits"):
        pts = truth(r["points"])
        assert len(set(pts)) == len(pts) == 8
        copies = {sum(1 << g[v] for v in pts) for g in automorphisms(4)}
        assert int(r["size"]) == len(copies) and covered.isdisjoint(copies)
        covered.update(copies)
        signs = {sum((1 << j) for j, v in enumerate(pts) if mask & (1 << v)) for mask in bank}
        t = Counter()
        for parts in triples:
            # Either exhibit an initial whole-class separator, or verify a
            # balanced contradiction. No absence claim needs a complete bank.
            if signs.intersection(parts):
                t["first"] += 1
            else:
                size = pending.pop((pts, parts))
                t["pair" if size == 2 else "three"] += 1
        assert all(t[key] == int(r[key]) for key in ("first", "pair", "three"))
        for key in t:
            freq[key] += len(copies)*t[key]
    assert len(covered) == comb(16, 8) and not pending
    assert sum(freq.values()) == comb(16, 8)*490
    print("eight points in four bits", sorted(freq.items()))


def verify_nine():
    rows = list(records("nine"))
    assert len(rows) == 16
    labels = {}
    for j, r in enumerate(rows):
        assert j == int(r["index"])
        a, b, c, d = [(j >> i) & 1 for i in range(4)]
        values = [0, 1+10*a-2*b-8*c-2*d, -1+6*a+2*b-10*d]
        assert values == [int(r[k]) for k in "ABC"]
        assert values.count(max(values)) == 1
        best = values.index(max(values))
        assert best == int(r["target"])
        if int(r["in_nine"]):
            labels[j] = best
    assert len(labels) == 9
    for k in range(3):
        left = {tuple(u+v for u, v in zip(coordinate(p, 4), coordinate(q, 4)))
                for p, q in combinations(labels, 2) if labels[p] == labels[q] == k}
        right = {tuple(u+v for u, v in zip(coordinate(p, 4), coordinate(q, 4)))
                 for p, q in combinations(labels, 2) if labels[p] != k and labels[q] != k}
        assert left & right
    print("strict winners on 16 points and 3 intersecting segments on the 9-point subset verified")


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--elapsed", type=int, default=0)
    a = p.parse_args()
    assert __debug__ and sys.flags.isolated and a.elapsed >= 0
    verify_three()
    verify_four()
    verify_nine()
    assert time.monotonic()-start+a.elapsed <= 7200


if __name__ == "__main__":
    main()
