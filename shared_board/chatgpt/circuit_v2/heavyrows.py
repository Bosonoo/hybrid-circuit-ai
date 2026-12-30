"""Lower bounds on a shared set of heavily updated memory rows.

Proof in HEAVYROWS.md and the accompanying article. Deliberately uses only
endpoints of the score certificates. The masks and observed row counts are
never supplied to the inference functions.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations
from pathlib import Path
import argparse
import csv
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rowload as rl
import readcone as rc


def restricted(pairs, cut, error=rl.SLACK, g=rl.GAIN):
    """Rows forced by separation on H, for any number of conflicting targets.

    We only use subsets of size at most three. When the forced mass is zero,
    a restricted query need not exist and the target is skipped altogether.
    """
    g, cut, error = map(rl.number, (g, cut, error))
    scores = []
    for a, b in pairs:
        m = rl.number(a)
        s = rl.mass(m, rl.number(b), cut, error, g)
        if s > 0:
            scores.append(max(-g, g+(m-g)/s))
    if not scores:
        return 0
    if not any(a+b > 0 for a, b in combinations(scores, 2)):
        return 1
    def distance(x, y):
        return max(0, (x+y)/(2*g))
    for trio in combinations(scores, 3):
        if all(distance(x, y)+distance(y, z) > 1 for x, y, z in permutations(trio)):
            return 3
    return 2


def certificate(lower, upper, pc):
    pairs = rl.strict_pairs(lower, upper)
    cut = F(pc, 100)
    old = rl.packing(pairs, cut)
    alt = restricted(pairs, cut)
    assert 0 <= max(old, alt) <= len(pairs)
    return dict(lost=len(pairs), original=old, restricted=alt, joint=max(old, alt))


def counts(lower, upper):
    z = [certificate(lower, upper, pc) for pc in rl.CUTS]
    for k in ("original", "restricted", "joint"):
        seq = [q[k] for q in z]
        assert sorted(seq, reverse=True) == seq
    return z


def read(what):
    with (HERE/"metrics"/(what+"_001.csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def key(z, label):
    return z[label], int(z["seed"]), int(z["pair"]), int(z["side"])


def archival():
    rc.verify_metadata()
    bank = rc.records()
    rc.regrade(bank)
    old = read("rowload_history")
    assert len(old) == 864
    for z in old:
        f, seed, j, side = key(z, "family")
        low = [bank[f, str(seed), "account"][j, side, a]["lower"] for a in range(3)]
        upper = [bank[f, str(seed), "gap"][j, side, a]["upper"] for a in range(3)]
        yield from audits("parent", f, seed, j, side, low, upper, z)
    triple = defaultdict(list)
    for z in read("rowload_trials"):
        triple[key(z, "mode")].append(z)
    fresh = read("rowload_histories")
    assert len(fresh) == len(triple) == 576
    for z in fresh:
        k = key(z, "mode")
        values = triple[k]
        assert len({v["role"] for v in values}) == len(values) == 3
        low = [F(int(v["old_l"]), 10**8) for v in values]
        upper = [F(int(v["gap_h"]), 10**8) for v in values]
        yield from audits("reader", *k, low, upper, z)


def audits(source, f, seed, j, side, low, hi, prev):
    for pc, scores in zip(rl.CUTS, counts(low, hi)):
        measured = int(prev.get("actual"+str(pc), -1))
        assert scores["original"] == int(prev[("gt" if source == "parent" else "lower")+str(pc)])
        if source == "reader":
            assert scores["joint"] <= measured
        yield dict(source=source, family=f, seed=seed, pair=j, side=side, pc=pc,
                   actual=measured, **scores)


def aggregate(rows):
    cells = defaultdict(list)
    for z in rows:
        cells[z["source"], z["family"], z["seed"], z["pc"]].append(z)
    out = []
    for (s, f, i, pc), group in sorted(cells.items()):
        assert len({(q["pair"], q["side"]) for q in group}) == len(group) == 96
        hist = Counter(x["joint"] for x in group)
        out.append(dict(source=s, family=f, seed=i, percent=pc, none=hist[0], one=hist[1],
                        two=hist[2], three=hist[3], bound_two=hist[2]+hist[3],
                        old_two=sum(q["original"] >= 2 for q in group),
                        improved=sum(q["joint"] > q["original"] for q in group),
                        rise=sum(q["joint"]-q["original"] for q in group),
                        lower=sum(q["joint"] for q in group),
                        actual=sum(q["actual"] for q in group) if s == "reader" else -1))
    assert len(out) == 60
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    opt = cli.parse_args()
    rows = list(archival())
    stats = aggregate(rows)
    assert stats == aggregate(reversed(rows))
    for idx in range(0, len(rows), 3000):
        rl.csv_file(rows[idx:idx+3000],
                    HERE/"metrics"/("heavyrows_detail_%03d.csv" % (idx//3000+1)), opt.write)
    rl.csv_file(stats, HERE/"metrics/heavyrows_main_001.csv", opt.write)
    chosen = [v for v in stats if v["percent"] == 25]
    for z in chosen:
        print(z["family"], z["seed"], z["old_two"], z["bound_two"], z["improved"], z["rise"])
    num = sum(z["improved"] for z in chosen if z["source"] == "reader")
    print("Primary lift", num, "of", 576, "gate", int(num >= 29))


if __name__ == "__main__":
    main()
