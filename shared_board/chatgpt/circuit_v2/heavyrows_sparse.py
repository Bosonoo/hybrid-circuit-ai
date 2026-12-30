"""HEAVYROWS measurement and analytic replay on the public endpoint files."""
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import argparse
import json
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heavyrows as h
from rowload import csv_file, CUTS

PAIRS = tuple(range(0, 48, 6))
KINDS = ("random", "ranked")
CUT = (0, 1, 2, 3, 4, 8, 16, 32)
RUNS = [(m, i) for i in (1, 2, 3) for m in ("both", "local")]


def shuffled(pair, side):
    return random.Random(801191+2*pair+side).sample(range(32), 32)


def signature(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def collect(root):
    records, checks = [], []
    stamps = {(r["mode"], int(r["seed"])): r["weights"] for r in h.read("rowload_fits")}
    for mode, seed in RUNS:
        path = root/"heavyrows"
        docs = [json.loads((path/f"check_{seed}_{mode}{p}.json").read_bytes())
                for p in ("", "_back")]
        doc = docs[0]["doc"]
        assert docs[1]["doc"] == doc
        assert doc["weights"] == stamps[mode, seed]
        assert doc["code"] == sha256((HERE/"heavyrows_exam.py").read_bytes()).hexdigest()
        checks.append(dict(mode=mode, seed=seed, forward=signature(doc),
                           reverse=signature(docs[1]["doc"]),
                           seconds=sum(v["seconds"] for v in docs)))
        records.extend(doc["cases"])
    assert len(records) == 1536
    return records, checks


def value(k, r):
    return r if k in ("mode", "kind", "mask") or k.startswith("proof") else int(r)


def rows_from_archive():
    rows = [{k: value(k, v) for k, v in r.items()} for r in h.read("heavyrows_sparse")]
    receipts = h.read("heavyrows_replay")
    assert len(rows) == 1536 and len(receipts) == 6
    assert all(z["forward"] == z["reverse"] for z in receipts)
    stamps = {(r["mode"], int(r["seed"])): r["weights"] for r in h.read("rowload_fits")}
    for z in receipts:
        m, i = z["mode"], int(z["seed"])
        picks = [r for r in rows if (r["mode"], r["seed"]) == (m, i)]
        doc = dict(cases=picks, weights=stamps[m, i],
                   code=sha256((HERE/"heavyrows_exam.py").read_bytes()).hexdigest())
        assert signature(doc) == z["forward"]
    return rows


def test(rows):
    ref = {(*h.key(r, "mode"), int(r["role"])): r for r in h.read("rowload_trials")}
    obs = {h.key(r, "mode"): r for r in h.read("rowload_histories")}
    table = {(*h.key(r, "mode"), r["kind"], r["budget"]): r for r in rows}
    assert len(table) == len(rows) == 1536
    examples = []
    for mode, seed in RUNS:
        for pair in PAIRS:
            for side in (0, 1):
                case = mode, seed, pair, side
                for budget in (0, 32):
                    d, e = (table[(*case, tag, budget)] for tag in KINDS)
                    assert all(d[k] == e[k] for k in d if k != "kind")
                for kind in KINDS:
                    prev = set()
                    for n in CUT:
                        r = table[(*case, kind, n)]
                        mask = r["mask"]
                        members = {j for j, t in enumerate(mask[1:]) if t == "y"}
                        assert len(members) == n and prev <= members and len(mask) == 33
                        assert mask[0] == "m" and set(mask[1:]) <= {"y", "n"}
                        if kind == "random":
                            assert members == set(shuffled(pair, side)[:n])
                        prev = members
                        lo, hi = [], []
                        for j in range(3):
                            contact = ref[(*case, j)]
                            a, b = r[f"lo{j}"], r[f"hi{j}"]
                            assert 0 <= b-a <= 500 and len(r[f"proof{j}"]) == 64
                            if n in (0, 32):
                                key = "old" if n == 0 else "gap"
                                assert (a, b) == (int(contact[key+"_l"]), int(contact[key+"_h"]))
                            lo.append(F(int(contact["old_l"]), 10**8))
                            hi.append(F(b, 10**8))
                        levels = h.counts(lo, hi)
                        previous = n
                        for pc, z in zip(CUTS, levels):
                            known = r["actual"+str(pc)]
                            assert 0 <= z["joint"] <= known <= previous
                            if n == 32:
                                assert known == int(obs[case]["actual"+str(pc)])
                            previous = known
                            examples.append(dict(mode=mode, seed=seed, pair=pair, side=side,
                                kind=kind, budget=n, percent=pc, actual=known,
                                ambiguous=sum(r[f"lo{j}"] <= 1000 and r[f"hi{j}"] >= -1000
                                              for j in range(3)), **z))
    return examples


def reports(examples):
    routine, contrasts = [], []
    summaries = defaultdict(list)
    safety = defaultdict(list)
    match = defaultdict(dict)
    for t in examples:
        k = (t["mode"], t["seed"], t["kind"], t["budget"], t["percent"])
        summaries[k].append(t)
        safety[t["percent"], min(t["actual"], 3)].append(t)
        if t["percent"] == 25 and t["budget"] == 4:
            j = (t["mode"], t["seed"], t["pair"], t["side"])
            match[j][t["kind"]] = t["lost"]
    for (m, i, kind, n, pc), items in sorted(summaries.items()):
        assert len(items) == 16
        routine.append(dict(mode=m, seed=i, kind=kind, budget=n, percent=pc, cases=len(items),
                    exact=sum(z["joint"] == z["actual"] for z in items),
                    **{k: sum(z[k] for z in items)
                       for k in ("lost", "ambiguous", "actual", "original", "restricted", "joint")}))
    for m, i in RUNS:
        pairs = [(z["random"], z["ranked"]) for w, z in match.items() if w[:2] == (m, i)]
        assert len(pairs) == 16
        a, b = map(sum, zip(*pairs))
        contrasts.append(dict(mode=m, seed=i, random=a, ranked=b, greater=int(b > a),
                              more=sum(x < y for x, y in pairs), same=sum(x == y for x, y in pairs),
                              fewer=sum(x > y for x, y in pairs)))
    controls = []
    for (pc, count), items in sorted(safety.items()):
        controls.append(dict(percent=pc, actual_bin=count, n=len(items),
                   over=sum(z["joint"] > z["actual"] for z in items),
                   exact=sum(z["joint"] == z["actual"] for z in items),
                   improved=sum(z["joint"] > z["original"] for z in items)))
    return dict(overview=routine, contrasts=contrasts, accuracy=controls)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--local", type=Path)
    opt = p.parse_args()
    if opt.local:
        cases, audit = collect(opt.local)
        test(cases)
        if opt.write:
            csv_file(audit, HERE/"metrics/heavyrows_replay_001.csv", True)
        csv_file(cases, HERE/"metrics/heavyrows_sparse_001.csv", opt.write)
    rows = rows_from_archive()
    results = reports(test(rows))
    assert results == reports(test(rows[::-1]))
    for label, data in results.items():
        csv_file(data, HERE/"metrics"/f"heavyrows_{label}_001.csv", opt.write)
    for r in results["contrasts"]:
        print(r)
    print("Strictly more", sum(r["greater"] for r in results["contrasts"]), "of 6")
    print("Overestimates", sum(r["over"] for r in results["accuracy"]))


if __name__ == "__main__":
    main()
