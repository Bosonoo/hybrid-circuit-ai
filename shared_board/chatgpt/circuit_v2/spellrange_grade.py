"""Recompute every public SPELLRANGE count, old join and receipt."""
import argparse
import csv
import json
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heavyrows import read
from heavyrows_sparse import RUNS, signature, csv_file
from coattain_grade import key, verified as old_trials

SCRIPTS = ("heavyrows_exam", "rowload_proof", "polywrite", "coattain", "spellrange", "spellrange_exam")
PREFIXES = ("od", "oq", "pd", "pq")


def packet(j):
    return HERE/"metrics"/f"spellrange_trials_{j:03d}.csv"


def collect(root, new):
    rows = []
    for j, (mode, seed) in enumerate(RUNS, 1):
        a, b = [json.loads((root/"spellrange"/f"{mode}_{seed}{t}.json").read_bytes())
                for t in ("", "_back")]
        assert a["doc"] == b["doc"]
        csv_file(a["doc"]["proofs"], packet(j), new)
        rows.append(dict(mode=mode, seed=seed, forward=signature(a["doc"]), reverse=signature(b["doc"]),
                         seconds=a["seconds"]+b["seconds"]))
    if new:
        csv_file(rows, HERE/"metrics/spellrange_replay_001.csv", True)


def reader():
    data = []
    unchanged = {"mode", "witness"} | {p+s for p in PREFIXES for s in ("_ids", "_a", "_f")}
    scripts = {k: sha256((HERE/(k+".py")).read_bytes()).hexdigest() for k in SCRIPTS}
    logs = read("spellrange_replay")
    assert [(v["mode"], int(v["seed"])) for v in logs] == RUNS
    weights = {(r["mode"], int(r["seed"])): r["weights"] for r in read("rowload_fits")}
    for j, z in enumerate(logs, 1):
        with packet(j).open(encoding="utf8", newline="") as f:
            rows = [{k: v if k in unchanged else int(v) for k, v in row.items()} for row in csv.DictReader(f)]
        who = z["mode"], int(z["seed"])
        assert rows and all(key(row)[:2] == who for row in rows)
        assert z["forward"] == z["reverse"] == signature(dict(scripts=scripts, proofs=rows, weights=weights[who]))
        data.extend(rows)
    old = {key(v): v for v in old_trials()}
    assert len(old) == len(data) == len(set(key(r) for r in data)) == 1691
    for r in data:
        v = old[key(r)]
        r["fixed"], r["adapt"] = v["fixed"], v["adapt"]
        assert 0 < r["programs"] <= r["calls"] and 0 <= r["overs"] <= 32*7
        assert (r["overs"] == 0) == (r["excess"] == 0)
        assert 0 <= r["excess"]
        for p in PREFIXES:
            full = "possible" if p[0] == "p" else "observed"
            ids = r[p+"_ids"]
            assert ids.startswith("i")
            pick = [int(x) for x in ids[1:].split(".")]
            size = r[p+"_size"]
            assert sorted(set(pick)) == pick and 1 <= len(pick) <= min(size, 32)
            assert 0 <= min(pick) <= max(pick) < r[full+"_count"]
            assert 1 <= size <= r[full+"_count"] <= 182
            assert 1 <= r[full+"_groups"] <= r[full+"_count"]
            f, a = F(r[p+"_f"]), F(r[p+"_a"])
            assert 0 < f <= a < 1
        scores = {m: values(r, m) for m in ("baseline", "observed", "possible")}
        for m in range(2):
            assert scores["possible"][m] >= scores["observed"][m] >= scores["baseline"][m]
    return data


def values(row, family):
    if family == "baseline":
        a, f = F(row["adapt"]), F(row["fixed"])
        return a-f, a/f
    d, q = family[0]+"d_", family[0]+"q_"
    ad, fd, aq, fq = [F(row[k]) for k in (d+"a", d+"f", q+"a", q+"f")]
    assert ad-fd >= aq-fq and aq/fq >= ad/fd
    return ad-fd, aq/fq


def name(r):
    return (r["pair"], r["role"] ^ r["side"] if r["role"] < 2 else r["role"])


def summary(mode, seed, family, rows):
    stats = [(name(r), *values(r, family)) for r in rows]
    return dict(mode=mode, seed=seed, family=family, n=len(stats), names=len({s for s, d, q in stats}),
                strict=sum(d > 0 for s, d, q in stats),
                strict_names=len({s for s, d, q in stats if d > 0}),
                material=sum(100*d >= 1 for s, d, q in stats),
                material_names=len({s for s, d, q in stats if 100*d >= 1}),
                five=sum(20*d >= 1 for s, d, q in stats),
                ten=sum(10*d >= 1 for s, d, q in stats),
                max_gain=str(max(d for s, d, q in stats)), max_ratio=str(max(q for s, d, q in stats)))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.local:
        collect(args.local, args.write)
    data = reader()
    output = []
    for mode, seed in RUNS+[("all", 0)]:
        items = [r for r in data if key(r)[:2] == (mode, seed) or mode == "all"]
        for family in ("baseline", "observed", "possible"):
            row = summary(mode, seed, family, items)
            assert row == summary(mode, seed, family, items[::-1])
            output.append(row)
    csv_file(output, HERE/"metrics/spellrange_summary_001.csv", args.write)
    print(*output[-3:], sep="\n")


if __name__ == "__main__":
    main()
