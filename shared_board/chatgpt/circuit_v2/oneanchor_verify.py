"""Exact verification of the finite ONEANCHOR projection theorem.

No LP, threshold oracle, model, pivot code or proof generator imported.
Coordinates at nonzero vertices are in {0,1}, least significant first.
"""
from collections import Counter
from itertools import permutations
from pathlib import Path
import argparse
import csv
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cubelabel_verify as independent


# Each three-digit comparison stands for vertex, winner, rival.
# Repetition means positive multiplicity. Vertices are binary integers.
TRADES = (
    "101 201 310",
    "101 601 710",
    "101 101 310 510 601",
    "101 202 310 512 721",
    "101 221 310 520 702",
    "301 501 601 710 710",
    "101 202 310 412 621",
    "101 202 310 432 513 623 731",
    "101 201 401 710",
)

# One forbidden binary upper set, one projected gap inequality per exception.
EXTRA = {"00011231": ("100", (-1, 1, 1)),
         "00011234": ("1001", (-1, 1, 1, 0)),
         "01122342": ("0100", (-1, -1, 1, 1)),
         "01122345": ("01001", (-1, -1, 1, 1, 0))}


def records(key):
    folder = Path(__file__).resolve().parent / "metrics"
    files = sorted(folder.glob("oneanchor_"+key+"_*.csv"))
    assert files
    for j, f in enumerate(files, 1):
        assert f.name == f"oneanchor_{key}_{j:03d}.csv"
        with f.open("r", encoding="ascii", newline="") as stream:
            for row in csv.DictReader(stream):
                assert None not in row.values() and None not in row
                yield row


def rowcode(w):
    names = list(dict.fromkeys(w))
    return "".join(str(names.index(i)) for i in w)


def rooted(w):
    return min(rowcode([w[j] for j in p]) for p in independent.automorphisms(3) if p[0] == 0)


def check_margins(w, slopes, gaps, margin):
    assert len(gaps) == len(set(w)) and gaps[0] == 0 and len(slopes) == 3*len(gaps)
    for v, y in enumerate(w):
        logits = [sum(slopes[3*i+t] for t in range(3) if (1 << t) & v) - g
                  for i, g in enumerate(gaps)]
        assert all(logits[y] - s >= margin for j, s in enumerate(logits) if j != y)


def check_proof(w, pairs):
    n = max(w)+1
    coef = [[0]*4 for _ in range(n)]
    assert pairs
    for u, a, b, mult in pairs:
        assert 0 <= u <= 7 and a != b and 0 <= b < n and w[u] == a
        assert type(mult) is int and mult > 0
        for j, bit in enumerate([1, u%2, u//2 % 2, u//4]):
            coef[a][j] += bit*mult
            coef[b][j] -= bit*mult
    for row in coef:
        assert row[1:] == [0]*3
    assert sum(row[0] for row in coef) == 0
    return tuple(-row[0] for row in coef[1:])


def lhs(w, sparse, target):
    choices = [(u, a, b) for u, a in enumerate(w) for b in range(max(w)+1) if b != a]
    assert len(sparse) == len({i for i, _ in sparse})
    assert all(type(i) is int and 0 <= i < len(choices) for i, _ in sparse)
    L = check_proof(w, [(*choices[i], m) for i, m in sparse])
    d = max(L)
    assert d > 0 and tuple(d*t for t in target) == L


def rules():
    # Extract the baselines ordered by each of nine short sums of margins.
    for line in TRADES:
        pairs = [tuple(map(int, x)) for x in line.split()]
        labels = {i for _, i, _ in pairs}
        assert labels == {j for _, _, j in pairs} == set(range(max(labels)+1))
        for p in independent.automorphisms(3):
            if p[0] != 0:
                continue
            sub = dict((p[u], x) for u, x, _ in pairs)
            z = tuple(sub.get(i, 0) for i in range(8))
            h = check_proof(z, [(p[u], a, b, 1) for u, a, b in pairs])
            slope = (-sum(h), *h)
            assert sum(int(t != 0) for t in slope) == 2
            yield sub, slope.index(min(slope)), slope.index(max(slope))


def obtain(w, catalog):
    graph = {}
    for k, (sub, i, j) in enumerate(catalog):
        names = {a:w[v] for v, a in sub.items()}
        if len(names) == len(set(names.values())) and all(w[v] == names[a] for v, a in sub.items()):
            if names[i]:
                g = str(names[i])+str(names[j])
                graph.setdefault(g, set()).add(k//6)
    e = set(graph)
    while True:
        new = e | {i+j for i, m in e for k, j in e if k == m}
        if new == e:
            break
        e = new
    needed = set()
    for (i, j), origins in graph.items():
        if not any(i+k in e and k+j in e for k in "1234567") and len(origins) == 1:
            needed.update(origins)
    return e, needed


def check_ray_family(word, edges, extra, weak):
    # Every upset indicator except one in each of the four tabulated
    # cases has a weak lifting. These four cones are proved separately.
    w = tuple(map(int, word))
    m = max(w)
    possible = {f"{i:0{m}b}" for i in range(1, 2**m)}
    indicators = {x for x in possible if all(x[int(i)-1] <= x[int(j)-1] for i, j in edges)}
    assert set(extra).isdisjoint(weak) and set(extra) | set(weak) == indicators
    if word in EXTRA:
        bad, ineq = EXTRA[word]
        assert set(extra) == {bad}
        lhs(w, extra[bad], ineq)
        # Change variables to x,y,z, then the two optional slack coordinates.
        def lift(t):
            x, y, z = t[:3]
            h = t[3] if word[1] == "1" else 0
            g = [h] if word[1] == "1" else []
            g += [h+x, h+y, h+z]
            if word[-1] != word[3]:
                g.append(h+x+t[-1])
            return "".join(map(str, g))
        rays = [(0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1)]
        basis = [list(b)+[0]*(m-3) for b in rays]
        basis += [[int(i == j) for i in range(m)] for j in range(3, m)]
        core = set() if word[1] == "0" else {"12", "13", "14"}
        if word[-1] != word[3]:
            core |= {"14"} if word[1] == "0" else {"15", "25"}
        assert core == set(edges)
        assert {lift(t) for t in basis} <= set(weak)
        assert sum(a*int(x) for a, x in zip(ineq, bad, strict=True)) < 0
    else:
        assert not extra
    for x, ray in weak.items():
        den, *slopes = map(int, ray.split("."))
        assert den > 0
        check_margins(w, slopes, [0]+[den*int(t) for t in x], 0)
    for i, j in permutations(range(1, m+1), 2):
        if f"{i}{j}" not in edges:
            assert any(x[i-1] > x[j-1] for x in weak)


def verify():
    independent.verify_three()
    expect = Counter(rooted(r["labels"]) for r in independent.full_words() if int(r["distance"]) == 0)
    assert len(expect) == 557 and sum(expect.values()) == 2674
    witnesses = Counter()
    stats = Counter()
    catalog = list(rules())
    assert len(catalog) == 54
    for row in records("atlas"):
        code = row["word"]
        n = expect.pop(code)
        assert n == int(row["weight"]) > 0
        w = tuple(map(int, code))
        size = 3*(max(w)+1)
        ref = list(map(int, row["strict"].split(".")))
        check_margins(w, ref[:size], [0]+ref[size:], 1)
        edges, extra, weak = (json.loads(row[tag]) for tag in ("orders", "extra", "weak"))
        for (i, j), proof in edges.items():
            assert i != j and 1 <= int(i) <= max(w) and 1 <= int(j) <= max(w)
            lhs(w, proof, [int(j == str(t))-int(i == str(t)) for t in range(1, max(w)+1)])
        check_ray_family(code, edges, extra, weak)
        predicted, essential = obtain(w, catalog)
        assert predicted == set(edges)
        for t in essential:
            witnesses[t] += n
        stats[len(edges), int(bool(extra))] += n
    assert not expect and len(witnesses) == 9
    print("ONEANCHOR integer certificates verified. Counts by order and extra", sorted(stats.items()))
    print("Indispensability witnesses for these nine templates", sorted(witnesses.items()))


if __name__ == "__main__":
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--elapsed", type=int, default=0)
    args = p.parse_args()
    assert __debug__ and sys.flags.isolated and args.elapsed >= 0
    verify()
    assert time.monotonic()-start+args.elapsed <= 7200
