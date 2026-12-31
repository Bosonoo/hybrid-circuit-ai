"""Materialize affine scores, or verify explicit conflicts, for all groups.

Run oneanchor_verify.py separately for the general projection theorem.
This witness replay uses no dictionary algorithm. It verifies scores
even for groups which use only a tiny subset of the 23 labels.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from math import lcm
from pathlib import Path
import argparse
import csv
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oneanchor_verify as proof


@lru_cache(None)
def chart(code):
    return catalog()[code]


@lru_cache(None)
def catalog():
    return {r["word"]:r for r in proof.records("atlas")}


@lru_cache(None)
def canon(z):
    return min((proof.rowcode([z[j] for j in p]), p)
               for p in proof.independent.automorphisms(3) if not p[0])


def identify(w):
    code, p = canon(tuple(w.index(i) for i in w))
    names = tuple(dict.fromkeys(w[i] for i in p))
    assert tuple(names[int(z)] for z in code) == tuple(w[j] for j in p)
    return code, p, names


def split(code, x):
    # Nonnegative combination of permitted weak lifts.
    parts = {}
    if code not in proof.EXTRA:
        last = 0
        for d in sorted(set(x)):
            if d:
                parts["".join(str(int(k >= d)) for k in x)] = d-last
                last = d
    else:
        short = code[1] == "0"
        h = 0 if short else x[0]
        i = int(not short)
        a, b, c = [v-h for v in x[i:i+3]]
        assert min(a, b, c) >= 0 and a <= b+c
        r = min(b, a)
        s = a-r
        for u, v, w, t, scale in [(1, 1, 0, 0, r), (1, 0, 1, 0, s),
                                   (0, 1, 0, 0, b-r), (0, 0, 1, 0, c-s),
                                   (0, 0, 0, 1, h)]:
            if scale > 0:
                ray = ([t] if i else [])+[u+t, v+t, w+t]
                if len(x) > len(ray):
                    ray.append(u+t)
                parts["".join(map(str, ray))] = scale
        if len(x) > i+3:
            parts["0"*(len(x)-1)+"1"] = x[-1]-x[i]
    assert all(t >= 0 for t in parts.values())
    assert all(sum(int(z[i])*w for z, w in parts.items()) == v for i, v in enumerate(x))
    return parts


@lru_cache(None)
def lift(code, gaps):
    """Return D, integer slopes with intercepts -D*g. D is positive."""
    row = chart(code)
    n = 3*len(gaps)
    ref = list(map(int, row["strict"].split(".")))
    # The input gaps and all strict inequalities have integer margin >= 1.
    scale = 1+sum(map(abs, ref[n:]))
    x = [scale*g-a for g, a in zip(gaps[1:], ref[n:], strict=True)]
    assert all(t >= 0 for t in x)
    weights = split(code, x)
    weak = json.loads(row["weak"])
    assert set(weights) <= set(weak), "gap outside the strict projection cone"
    lifts = [(w, *map(int, weak[key].split("."))) for key, w in weights.items()]
    d = lcm(*(v[1] for v in lifts))
    slopes = [d*ref[j]+sum(v[0]*(d//v[1])*v[2+j] for v in lifts) for j in range(n)]
    assert min(slopes) >= 0
    D = d*scale
    proof.check_margins(tuple(map(int, code)), slopes, [D*v for v in gaps], 1)
    return D, tuple(slopes)


def materialize(w, gaps):
    """Expand into all competing classes in the original order, slopes label-major."""
    size = len(gaps)
    code, p, names = identify(w)
    D, u = lift(code, tuple(gaps[j] for j in names))
    coef = [0]*(3*size)
    if len(names) > 1:
        boost = D*(1+max(gaps))
        for i, label in enumerate(names):
            for a, b in enumerate((1, 2, 4)):
                coef[3*label+p[b].bit_length()-1] = u[3*i+a]+boost
    return D, coef


def explicit(z, gaps):
    """Score all competitors at each point and insist on a unique maximum."""
    den, S = materialize(z, gaps)
    base = [-den*v for v in gaps]
    for mask, target in enumerate(z):
        trial = base.copy()
        for j in range(3):
            if mask & (1 << j):
                trial = [x+y for x, y in zip(trial, S[j::3], strict=True)]
        assert trial.index(max(trial)) == target and trial.count(max(trial)) == 1


def unpack(s):
    out = tuple(ord(x)-97 for x in s)
    assert min(out) >= 0 and max(out) < 23
    return out


def raw(key):
    folder = Path(__file__).resolve().parent / "metrics"
    found = {}
    for j, path in enumerate(sorted(folder.glob(key+"_items_*.csv")), 1):
        assert path.name == f"{key}_items_{j:03d}.csv"
        with path.open(encoding="ascii", newline="") as f:
            for r in csv.DictReader(f):
                uid = r["seed"], r["arm"], r["panel"], r["j"]
                assert uid not in found
                found[uid] = r
    assert len(found) == 5220
    return found


def local_failures(grid):
    bad = []
    for i, z in enumerate(grid):
        code, p, _ = identify(z)
        if code not in catalog():
            bad.append(i)
    return tuple(bad)


def checks(grid, label, detail):
    n = len(grid)
    assert all(t[0] == grid[0][0] for t in grid)
    if label == "local":
        assert local_failures(grid) == unpack(detail)
        return
    if label == "cycle":
        assert not local_failures(grid)
        V, donors = map(unpack, detail.split(":"))
        assert len(set(V)) == len(V) > 1
        for i, j, d in zip(V, V[1:]+V[:1], donors, strict=True):
            code, _, names = identify(grid[d])
            x, y = names.index(i), names.index(j)
            proofs = json.loads(chart(code)["orders"])
            assert str(x)+str(y) in proofs, "uncertified step in the proposed cycle"
            dual = proofs[str(x)+str(y)]
            target = [int(k == y)-int(k == x) for k in range(1, len(names))]
            proof.lhs(tuple(map(int, code)), dual, target)
        return
    ranks = unpack(detail)
    assert label in ("tied", "rank") and (max(ranks) == 1) == (label == "tied")
    assert len(ranks) == n and ranks.count(0) == 1 and ranks[grid[0][0]] == 0
    gaps = tuple(2**max(ranks)-2**(max(ranks)-r) for r in ranks)
    need = False
    for z in grid:
        explicit(z, gaps)
        code, _, _ = identify(z)
        need |= bool(json.loads(chart(code)["orders"]))
    assert need == (label == "rank")


def verify():
    proof.verify()
    raw_w, raw_t = raw("writeback"), raw("twoinks")
    seen = set()
    labels = defaultdict(Counter)
    for r in proof.records("joint"):
        u = r["seed"], r["arm"], r["panel"], r["j"]
        q = ("refer", "name", "redirect").index(r["question"])
        assert (u, q) not in seen
        seen.add((u, q))
        sent = unpack(raw_w[u]["decisions"][0])[0]
        ids = unpack(raw_t[u]["paths"])
        assert len(ids) == 552
        grid = [tuple(ids[d+23*q+69*m] for m in range(8)) for d in range(23)]
        assert len(set(grid[sent])) == 1
        checks(grid, r["verdict"], r["evidence"])
        labels[u[:3]+(r["question"],)][r["verdict"]] += 1
    assert len(seen) == 15660
    print("Shared intercept certificates", sum(labels.values(), Counter()))
    for r in proof.records("summary"):
        key = r["seed"], r["arm"], r["panel"], r["question"]
        c = labels.pop(key)
        assert c.total() == int(r["groups"])
        assert all(int(r[k]) == c[k] for k in ("tied", "rank", "local", "cycle"))
    assert not labels


if __name__ == "__main__":
    clock = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--elapsed", type=int, default=0)
    a = p.parse_args()
    assert __debug__ and sys.flags.isolated and a.elapsed >= 0
    verify()
    assert time.monotonic()-clock+a.elapsed <= 7200
