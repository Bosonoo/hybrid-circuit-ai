"""Public POLYWRITE counts, optional comparison to a complete local replay."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heavyrows as hr
from heavyrows_sparse import RUNS, signature
from rowload import csv_file

UNIT = 100_000_000
GAIN = UNIT//100
TOL = 1000
SCRIPTS = ("heavyrows_exam", "rowload_proof", "polywrite", "polywrite_exam")


def load(root):
    checks, rows = [], []
    for mode, i in RUNS:
        files = [json.loads((root/"polywrite"/f"{mode}_{i}{suffix}.json").read_bytes())
                 for suffix in ("", "_back")]
        front, reverse = (t["doc"] for t in files)
        assert front == reverse
        checks.append(dict(mode=mode, seed=i, seconds=sum(t["seconds"] for t in files),
                           weights=front["weights"], forward=signature(front), reverse=signature(reverse)))
        rows.extend(front["proofs"])
    return checks, rows


def recovered():
    numeric = lambda k, v: v if k in ("digest", "mode") else int(v)
    data = [{k: numeric(k, v) for k, v in r.items()} for r in hr.read("polywrite_trials")]
    scripts = {k: sha256((HERE/(k+".py")).read_bytes()).hexdigest() for k in SCRIPTS}
    receipts = hr.read("polywrite_replay")
    assert [(t["mode"], int(t["seed"])) for t in receipts] == RUNS
    weights = {(t["mode"], int(t["seed"])): t["weights"] for t in hr.read("rowload_fits")}
    for z in receipts:
        k = z["mode"], int(z["seed"])
        subset = [v for v in data if (v["mode"], v["seed"]) == k]
        stamp = signature(dict(weights=weights[k], proofs=subset, scripts=scripts))
        assert z["weights"] == weights[k] and z["forward"] == z["reverse"] == stamp
    return data


def verify(data):
    def key(r):
        return (*hr.key(r, "mode"), int(r["role"]))
    table = {key(r): r for r in hr.read("rowload_trials") if int(r["old_l"]) > TOL}
    assert len(data) == len(table) == 1691 and set(table) == {key(r) for r in data}
    for r in data:
        ref = table[key(r)]
        assert (r["observed_l"], r["observed_h"]) == (int(ref["gap_l"]), int(ref["gap_h"]))
        assert r["observed_h"]+r["residual"] >= r["after_l"]
        assert r["blind_l"] <= r["after_h"]
        assert r["base_l"] <= r["adapt_h"] and r["fixed_l"] <= r["adapt_h"]
        for k in ("base", "fixed", "adapt", "blind", "after", "observed"):
            lo, hi = r[k+"_l"], r[k+"_h"]
            assert 0 <= hi-lo <= TOL
            if k in ("base", "fixed", "adapt"):
                assert 0 <= lo <= hi <= UNIT
        # Fully independent old-margin lower and upper conversions.
        for side, typ in (("l", 0), ("h", 1)):
            val = int(ref["old_"+side])
            den = 12*UNIT+val
            assert r["base_"+side] == (val*UNIT+typ*(den-1))//den


def sign(r, stem):
    return int(r[stem+"_l"] > TOL)-int(r[stem+"_h"] < -TOL)


def summary(mode, seed, data):
    rec = dict(mode=mode, seed=seed, n=len(data), atoms=sum(z["atoms"] for z in data),
               max_slack=max(z["residual"] for z in data))
    for k in ("base", "fixed", "adapt"):
        for suffix in ("l", "h"):
            rec[k+"_"+suffix] = median(r[k+"_"+suffix] for r in data)
        rec[k+"_width"] = max(r[k+"_h"]-r[k+"_l"] for r in data)
    for key in ("base", "fixed"):
        lower = [v["adapt_l"]-v[key+"_h"] for v in data]
        upper = [v["adapt_h"]-v[key+"_l"] for v in data]
        rec[key+"_sure"] = sum(k >= GAIN for k in lower)
        rec[key+"_possible"] = sum(k >= GAIN for k in upper)
        rec[key+"_lift_l"] = median(lower)
        rec[key+"_lift_h"] = median(upper)
    for name in ("blind", "after", "observed"):
        rec[name+"_p"] = sum(sign(z, name) > 0 for z in data)
        rec[name+"_n"] = sum(sign(z, name) < 0 for z in data)
        rec[name+"_u"] = sum(sign(z, name) == 0 for z in data)
    rec["help"] = sum(sign(z, "blind") < 0 < sign(z, "after") for z in data)
    rec["fragile"] = sum(sign(z, "after") < 0 < sign(z, "observed") for z in data)
    rec["inverted"] = sum(sign(z, "observed") < 0 < sign(z, "after") for z in data)
    return rec


def grade(rows):
    verify(rows)
    sub = [summary(m, i, [v for v in rows if v["mode"] == m and v["seed"] == i])
           for m, i in RUNS]
    all_cases = summary("all", 0, rows)
    for key in ("n", "help", "fragile", "base_sure", "fixed_sure", "atoms"):
        assert all_cases[key] == sum(t[key] for t in sub)
    return sub+[all_cases]


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    opt = argparse.ArgumentParser(description=__doc__)
    opt.add_argument("--local", type=Path)
    opt.add_argument("--write", action="store_true")
    args = opt.parse_args()
    if args.local:
        checks, trials = load(args.local)
        verify(trials)
        if args.write:
            csv_file(checks, HERE/"metrics/polywrite_replay_001.csv", True)
        csv_file(trials, HERE/"metrics/polywrite_trials_001.csv", args.write)
    rows = recovered()
    out = grade(rows)
    assert out == grade(rows[::-1])
    csv_file(out, HERE/"metrics/polywrite_summary_001.csv", args.write)
    print(out[-1])


if __name__ == "__main__":
    main()
