"""CUBELABEL. Exact integer construction for the three-switch classification.

No model, dataset, numerical solver or third-party dependencies. Coordinates
are bit 0 first. Labels are equalities of class names, listed by vertex 0..7.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path
import argparse
import csv
import io
import sys
import time

METRICS = Path(__file__).resolve().parent/"metrics"

# The rows give the new vertex assignment for each OLD class. Old multisets
# contain every supported point once, except for the second 0 on the third row.
TYPES = {
    "face": ("0110....", ((1, 2), (0, 3))),
    "central": ("01....10", ((1, 6), (0, 7))),
    "triangle": ("011.1..0", ((1, 2, 4), (0, 0, 7))),
    "triple": ("..011220", ((3, 6), (2, 5), (4, 7))),
    "four": ("01123023", ((1, 4), (0, 3), (2, 7), (5, 6))),
}
NAMES = tuple(TYPES)


def table(key, rows, write, chunk=4000):
    assert rows
    seen = []
    for j, a in enumerate(range(0, len(rows), chunk), 1):
        p = METRICS / f"cubelabel_{key}_{j:03d}.csv"
        buf = io.StringIO()
        out = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows[a:a+chunk]:
            assert list(row) == list(rows[0])
            out.writerow(row)
        b = buf.getvalue().encode("ascii")
        assert len(b) < 900000
        if write and not p.exists():
            with p.open("xb") as f:
                f.write(b)
        assert p.read_bytes().replace(b"\r\n", b"\n") == b, p
        seen.append(p)
    assert seen == sorted(METRICS.glob(f"cubelabel_{key}_???.csv"))


def clock(start, carried):
    assert __debug__ and sys.flags.isolated and carried >= 0
    if time.monotonic()-start+carried > 7200:
        raise RuntimeError("CUBELABEL time limit")


def vector(d, j):
    return (1, *(1 if j & (1 << i) else -1 for i in range(d)))


def inner(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def name(row):
    code = {}
    return "".join(str(code.setdefault(x, len(code))) for x in row)


def partitions(prefix="0"):
    if len(prefix) == 8:
        yield prefix
    else:
        for digit in range(int(max(prefix))+2):
            yield from partitions(prefix+str(digit))


@lru_cache(None)
def symmetries(d):
    return tuple(tuple(sum(1 << j for j, k in enumerate(p) if (x ^ a) & (1 << k))
                       for x in range(2**d))
                 for a in range(2**d) for p in permutations(range(d)))


@lru_cache(None)
def cuts(d):
    """One small integer witness per sign pattern. Completeness is not assumed."""
    assert d in (3, 4)
    radius = d*2-4
    found = {}
    points = [vector(d, j) for j in range(2**d)]
    for w in product(range(-radius, radius+1), repeat=d+1):
        if sum(w) % 2:
            mask = sum(1 << j for j, v in enumerate(points) if inner(w, v) > 0)
            found.setdefault(mask, w)
    return found


def cut_table(d):
    return [dict(mask=m, **{"w"+str(j): x for j, x in enumerate(w)})
            for m, w in sorted(cuts(d).items())]


@lru_cache(None)
def prototypes():
    rows = []
    for kind, (word, replacement) in TYPES.items():
        support = [i for i, x in enumerate(word) if x != "."]
        before = [[j for j in support if word[j] == str(h)] for h in range(len(replacement))]
        if kind == "triangle":
            before[0].append(0)
        assert sorted(sum(before, [])) == sorted(sum(replacement, ()))
        for j, (a, b) in enumerate(zip(before, replacement, strict=True)):
            assert all(word[v] != str(j) for v in b)
            vsum = lambda bag: tuple(map(sum, zip(*(vector(3, v) for v in bag))))
            assert vsum(a) == vsum(b)
        seen = set()
        for perm in symmetries(3):
            domain = tuple(j for j in range(8) if perm[j] in support)
            pattern = name(word[perm[j]] for j in domain)
            seen.add((domain, pattern))
        rows += [(kind, dom, pat) for dom, pat in sorted(seen)]
    return tuple(rows)


def defects(r):
    """None represents a missing winner. Zero is a valid class."""
    assert len(r) == 8
    return [(kind, sum(1 << v for v in dom))
            for kind, dom, pat in prototypes()
            if all(r[j] is not None for j in dom) and name(r[j] for j in dom) == pat]


def first_hit(blocks):
    for cost in range(9):
        for removed in combinations(range(8), cost):
            points = sum(1 << j for j in removed)
            if all(points & mask for _, mask in blocks):
                return points
    raise AssertionError("no cover")


def peel(r, deleted):
    """Certificate of a linear test list for the retained vertices."""
    remaining = 255 ^ deleted
    sequence = []
    while remaining:
        for positive in sorted(cuts(3)):
            part = remaining & positive
            if not part:
                continue
            c = r[(part & -part).bit_length()-1]
            block = sum(1 << j for j in range(8) if r[j] == c)
            if remaining & block == part:
                sequence.append((c, positive))
                remaining ^= part
                break
        else:
            raise ValueError((r, deleted))
    return sequence


@lru_cache(None)
def certificate(word):
    obs = defects(word)
    seen = Counter(q for q, _ in obs)
    hit = first_hit(obs)
    plan = peel(word, hit)
    return dict(labels=word, classes=len(set(word)), distance=hit.bit_count(),
                **{key: seen[key] for key in NAMES}, hit=hit,
                order="".join(c for c, _ in plan), cuts=".".join(str(m) for _, m in plan))


def census(reverse=False):
    all_words = sorted(partitions(), reverse=reverse)
    rows = sorted((certificate(word) for word in all_words), key=lambda t:t["labels"])
    assert len(rows) == len({r["labels"] for r in rows}) == 4140
    assert sum(r["distance"] == 0 for r in rows) == 2674
    assert {r["labels"] for r in rows if r["distance"] >= 3} == {"01233210"}
    return rows


def counts(rows):
    result = []
    for k in range(1, 9):
        sub = [r for r in rows if r["classes"] == k]
        residual = [r for r in sub if not any(r[q] for q in NAMES[:3])]
        result.append(dict(classes=k, total=len(sub), d0=sum(r["distance"] == 0 for r in sub),
                           d1=sum(r["distance"] == 1 for r in sub),
                           d2=sum(r["distance"] == 2 for r in sub),
                           d3=sum(r["distance"] == 3 for r in sub),
                           two_colour_clear=len(residual),
                           extra=sum(r["distance"] > 0 for r in residual)))
    return result


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    a = p.parse_args()
    clock(start, a.elapsed)
    rows = census(a.reverse)
    table("cuts3", cut_table(3), a.write)
    table("partitions", rows, a.write, 4200)
    table("counts", counts(rows), a.write)
    clock(start, a.elapsed)
    print(len(rows), "partitions", len(prototypes()), "placements", counts(rows))


if __name__ == "__main__":
    main()
