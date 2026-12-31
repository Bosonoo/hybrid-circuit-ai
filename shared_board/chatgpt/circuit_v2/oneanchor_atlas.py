"""ONEANCHOR. Project each strict winner cone onto its scores at zero.

Integer dictionary calculations propose witnesses. oneanchor_verify.py
can check the finite proof without any optimization procedures.
"""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import argparse
import csv
import io
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cubelabel as c
import oneanchor_solve as s


def table(key, rows, write, chunk=3000):
    assert rows
    seen = []
    for j, a in enumerate(range(0, len(rows), chunk), 1):
        p = c.METRICS / f"oneanchor_{key}_{j:03d}.csv"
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
    assert seen == sorted(c.METRICS.glob(f"oneanchor_{key}_???.csv"))


ROOTED = [p for p in c.symmetries(3) if p[0] == 0]


def orient(w):
    return min((c.name(w[j] for j in p), tuple(dict.fromkeys(w[j] for j in p)))
               for p in ROOTED)


def vector(row):
    return ".".join(map(str, row))


def encode(data):
    return json.dumps(data, separators=(",", ":"))


def sparse(row):
    return [[i, v] for i, v in enumerate(row) if v]


def solve(word, count):
    w = tuple(map(int, word))
    n = max(w)
    A, P, _ = s.scheme(w)
    joint = [r+q for r, q in zip(A, P, strict=True)]
    if n:
        den, ref = s.solve(joint)
        assert den > 0
    else:
        ref = (0,)*3
    edges = {}
    for i, j in permutations(range(n), 2):
        row = [0]*len(joint[0])
        row[-n+i], row[-n+j] = 1, -1
        d, data = s.solve(joint+[row], [1]*len(joint)+[0])
        if d < 0:
            # With one extra constraint g_i >= g_j. Each column of
            # slopes cancels. Complete a nonpositive gap column with
            # the corresponding zero-mask comparison.
            proof = list(data[:-1])
            target = [-x*data[-1] for x in row[-n:]]
            assert data[-1] > 0
            for k, col in enumerate(zip(*P, strict=True)):
                diff = target[k]-s.dot(col, proof)
                assert diff >= 0
                proof[k] += diff
            edges[str(i+1)+str(j+1)] = sparse(proof)
    weak, bad = {}, {}
    for x in product((0, 1), repeat=n):
        if not any(x):
            continue
        gaps = (0, *x)
        if any(gaps[int(i)] > gaps[int(j)] for i, j in edges):
            continue
        d, v = s.direct(w, gaps, weak=True)
        key = "".join(map(str, x))
        if d < 0:
            bad[key] = sparse(v)
        else:
            weak[key] = vector([d, *v])
    return dict(word=word, weight=count, strict=vector(ref),
                orders=encode(edges), extra=encode(bad), weak=encode(weak))


def census(reverse):
    population = Counter(orient(w)[0] for w in c.partitions() if not c.defects(w))
    assert sum(population.values()) == 2674
    res = [solve(word, population[word]) for word in sorted(population, reverse=reverse)]
    return sorted(res, key=lambda r:r["word"])


def main():
    begin = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    z = p.parse_args()
    c.clock(begin, z.elapsed)
    rows = census(z.reverse)
    table("atlas", rows, z.write, 200)
    print("ONEANCHOR", len(rows), sum(r["weight"] for r in rows),
          "strict, weak", sum(len(json.loads(r["weak"])) for r in rows),
          "order", sum(len(json.loads(r["orders"])) for r in rows),
          "extra", [r["word"] for r in rows if json.loads(r["extra"])])
    c.clock(begin, z.elapsed)


if __name__ == "__main__":
    main()
