"""COATTAIN. Verify receipts, public fractions, joins and derived counts."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heavyrows import read
from heavyrows_sparse import RUNS, signature, csv_file
import polywrite_grade as pw

FIELDS = ("base", "fixed", "adapt")
UNIT = 100_000_000
SCRIPTS = ("heavyrows_exam", "rowload_proof", "polywrite", "coattain", "coattain_exam")


def from_local(root, new):
    logs, trials = [], []
    for mode, seed in RUNS:
        front, back = (json.loads((root/"coattain"/f"{mode}_{seed}{tail}.json").read_bytes())
                       for tail in ("", "_back"))
        a, b = front["doc"], back["doc"]
        assert a == b
        logs.append(dict(mode=mode, seed=seed, forward=signature(a), reverse=signature(b),
                         seconds=front["seconds"]+back["seconds"]))
        trials.extend(a["proofs"])
    csv_file(trials, HERE/"metrics/coattain_trials_001.csv", new)
    if new:
        csv_file(logs, HERE/"metrics/coattain_replay_001.csv", True)


def key(r):
    return r["mode"], int(r["seed"]), int(r["pair"]), int(r["side"]), int(r["role"])


def verified():
    keep = {"mode", "witness", *FIELDS}
    trials = [{k: v if k in keep else int(v) for k, v in row.items()} for row in read("coattain_trials")]
    logs = read("coattain_replay")
    weights = {(z["mode"], int(z["seed"])): z["weights"] for z in read("rowload_fits")}
    scripts = {k: sha256((HERE/(k+".py")).read_bytes()).hexdigest() for k in SCRIPTS}
    assert [(z["mode"], int(z["seed"])) for z in logs] == RUNS
    for r in logs:
        uid = r["mode"], int(r["seed"])
        parts = [z for z in trials if key(z)[:2] == uid]
        h = signature(dict(scripts=scripts, proofs=parts, weights=weights[uid]))
        assert r["forward"] == r["reverse"] == h
    data = pw.recovered()
    pw.verify(data)
    old = {key(r): r for r in data}
    assert len(old) == len(trials) == len(set(key(r) for r in trials)) == 1691
    for r in trials:
        item = old[key(r)]
        b, f, a = [F(r[k]) for k in FIELDS]
        assert 0 < b <= f <= a < 1
        for z, t in zip((b, f, a), FIELDS):
            assert item[t+"_l"] <= z*UNIT <= item[t+"_h"]
        assert 1 <= r["support"] <= 32 and 1 <= r["basic"] <= 32
        assert 0 <= r["matched"] <= item["atoms"] and 0 <= r["arg"] < item["atoms"]
        if r["matched"]:
            assert a == f and r["games"] == 2
        else:
            assert r["support"] > 1 and r["games"] == item["atoms"]+2
    return trials


def summary(mode, seed, subset):
    rows = [tuple(F(v[k]) for k in FIELDS) for v in subset]
    unit = F(1, 100)
    return dict(mode=mode, seed=seed, n=len(subset),
                games=sum(v["games"] for v in subset),
                max_pivots=max(v["pivots"] for v in subset),
                support_one=sum(v["support"] == 1 for v in subset),
                support_max=max(v["support"] for v in subset),
                shared=sum(v["matched"] > 0 for v in subset),
                tied=sum(a == f for b, f, a in rows),
                fixed_over_base=sum(f > b for b, f, a in rows),
                adapt_over_fixed=sum(a > f for b, f, a in rows),
                adapt_over_base=sum(a > b for b, f, a in rows),
                fixed_material=sum(f-b >= unit for b, f, a in rows),
                extra_material=sum(a-f >= unit for b, f, a in rows),
                total_material=sum(a-b >= unit for b, f, a in rows))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.local:
        from_local(args.local, args.write)
    data = verified()
    rows = [summary(m, i, [v for v in data if key(v)[:2] == (m, i)]) for m, i in RUNS]
    rows.append(summary("all", 0, data))
    assert rows[-1] == summary("all", 0, data[::-1])
    csv_file(rows, HERE/"metrics/coattain_summary_001.csv", args.write)
    print(rows[-1])


if __name__ == "__main__":
    main()
