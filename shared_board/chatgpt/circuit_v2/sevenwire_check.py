"""SEVENWIRE. Check the complete witness, gap scales and sample exchange histories."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement, product
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import markwire_cases as mc
from pairwire import table
import sevenwire as sw
import sevenwire_verify as cert
from crestwire_check import noise


def guards():
    out = []
    for a, b in combinations_with_replacement((0, 1, 3, 5), 2):
        missing = sw.unused(a+b)
        assert sw.LETTERS[a] != missing and sw.LETTERS[b] != missing
        assert 4 <= missing <= 6
        checks = 0
        for t in (F(0), F(1, 14)):
            assert 5*(1+t/2)/12 <= F(1, 2)-F(1, 16)
            observed = [sw.adjusted(d, missing, t) for d in range(7) if d != missing]
            assert min(y-x for x,y in zip(observed, observed[1:])) >= 1+t
            for y, marker in product((0, 1), repeat=2):
                idle = 1-marker + t*(marker-y)
                legal = (3, 4, 5, 6) if marker else tuple(range(y, y+3))
                for d in legal:
                    if d == missing:
                        continue
                    fd = sw.adjusted(d, missing, t)
                    assert 0 <= fd <= 6 and 0 <= idle <= 1 and 0 <= idle + fd/3 - 1 <= 1
                    checks += 1
        out.append(dict(a=a, b=b, total=a+b, missing=missing, checks=checks))
    return out


def regimes(k, m):
    if m <= 5:
        for j, w in enumerate(mc.paired(k+1)):
            for pat in (-1, 0, 1, 2):
                yield w, 10**28+7 if pat > 0 else 0, pat
        for i in (0, 1, m-1, k-m-1, k-m, k, k+1):
            pairs = [(1+t%2, 3+t%3) if t != i else (0, 1) for t in range(k+1)]
            yield mc.build(6, 0, pairs)[0], 0, 1
        yield mc.build(2, 0, [(0,1)]*(k+1))[0], 0, -1
    else:
        yield mc.paired(k+1)[0], 0, 1
        yield mc.paired(k+1)[1], 10**19, 2


def run(k, m, idle, name, reverse):
    deck = list(regimes(k, m))
    stamps = []
    checks = repeated = partners = scores = tight = 0

    def monitor(reader, words, floor):
        nonlocal checks, repeated, partners
        j = len(reader.reports)
        if j <= reader.r:
            return
        index = j-1-reader.r
        participants = [w for w in words if (w >> j) & 1]
        assert len(participants) == 2

        def record(w):
            before = [(w >> t) & 1 for t in range(1, reader.r+1)]
            if w & 1:
                if 1 not in before:
                    before.append(1)
                else:
                    before[before.index(1)] = 0
            color = sum(1 << t for t, flag in enumerate(before) if flag)
            return color, (w >> (reader.r+1)) % (1 << index)

        if index < m:
            levels = [tuple(reader.book.forward(*record(w), index))[index] for w in participants]
            tags = [sw.LETTERS[q] for q in levels]
            assert reader.skips[index] not in tags
            repeated += int(tags[0] == tags[1])
            checks += 1
        for u,v in (participants, participants[::-1]):
            reader.low = reader.x
            assert reader.read(*record(u), index) == record(v)
            assert reader.low >= floor
            partners += 1

    for w, extra, pat in (deck[::-1] if reverse else deck):
        truth = mc.forward(w, k+1)
        x = F(1, len(w)+extra)
        K = 17 if pat == 1 else 1
        t = min(K*x, F(1, 2))/7
        slack = dict(clean=1, half=F(1, 2), small=F(1, 10**27), closed=0, beyond=-t/2)[name]
        floor = x*(slack+t)/2
        tape = sw.simulate(w, k, m, idle, noise(pat), extra, K, name, monitor)
        texts = [str(w), str(extra), str(pat)]
        for out, bits in zip(tape, truth[1:], strict=True):
            for p, z in zip(out, bits + (0,)*bool(extra), strict=True):
                assert p*(2*z-1) >= floor
                tight += int(abs(p) == floor)
                scores += 1
            texts.append(str(out))
        stamps.append(sha256("|".join(texts).encode("ascii")).digest())
    return dict(k=k, m=m, idle=idle, regime=name, runs=len(deck),
                exclusions=checks, repeated=repeated, partners=partners, scores=scores,
                tight=tight, digest=sha256(b"".join(sorted(stamps))).hexdigest())


def grade(reverse):
    coverage = cert.catalog()
    for row in coverage:
        cap, parts = sw.optimal(row["m"])
        assert cap == row["capacity"] and int(max(parts) >= 3) == row["spare"]
        assert sum(parts) == row["m"]
    sizes = [(8,3), (11,4), (14,5), (16,6), (19,7), (22,8),
             (25,9), (28,10), (42,15), (84,30)]
    todo = [(k,m,p,r) for k,m in sizes for p in (0,1)
            for r in (("clean","half","small","closed","beyond") if m<=5 else ("closed","beyond"))]
    rows = [run(*u, reverse) for u in (todo[::-1] if reverse else todo)]
    return dict(seven_blocks=cert.witness(reverse), seven_guards=guards(),
                seven_range=coverage, seven_scores=rows[::-1] if reverse else rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    a = cli.parse_args()
    assert not (a.write and a.reverse)
    start = monotonic()
    for key, rows in grade(a.reverse).items():
        table(key, rows, a.write)
        print({k:sum(r[k] for r in rows) for k in rows[0] if k in
               ("checks","pairs","covered","runs","exclusions","repeated","partners","scores","tight")})
    print("Seconds",round(monotonic()-start,3))
