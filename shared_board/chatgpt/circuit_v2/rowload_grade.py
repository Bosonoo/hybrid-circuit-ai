"""Public regrade and optional local evidence extraction for the six ROWLOAD fits.

Default reads only public symbolic outcomes, margin endpoints and row counts.
To compare a refit omit --write. File serialization and timing may differ.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from statistics import median
from pathlib import Path
import argparse
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rowload as rl

EPS = 1000
UNIT = 100_000_000
N = 288
MODES = ("both", "local")
HEADS = ("old", "gap", "plain", "delay", "ask", "pos")
SCORES = ("plain", "delay", "ask")
KEYS = tuple(product((1, 2, 3), MODES))


def ident(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def collect(path):
    raw = defaultdict(list)
    for i, mode in KEYS:
        d = path / f"seed{i}" / mode
        cfg = json.loads((d.parent / "settings.json").read_bytes())
        run = json.loads((d/"result.json").read_bytes())
        first = json.loads((d/"exam.json").read_bytes())
        second = json.loads((d/"reverse.json").read_bytes())
        assert first == second and ident(first) == ident(second)
        assert cfg["seed"] == i and ident(cfg) == first["config"]
        assert first["weights"] == run["weights"] and run["last"] == cfg["steps"] == 2048
        assert run["through"] == 110
        assert run["stamp"] == ident(dict(settings=ident(cfg), mode=mode))
        steps = sum([json.loads((d/f"steps{q}.json").read_bytes()) for q in range(8)], [])
        assert ident(steps) == run["history"]
        for name, doc in {**cfg["code"], **first["examiner"]}.items():
            assert sha256((HERE/(name+".py")).read_bytes()).hexdigest() == doc, name
        cookie = dict(mode=mode, seed=i)
        raw["fits"].append(dict(**cookie, parameters=cfg["count"], version=cfg["engine"],
                steps=cfg["steps"], seconds=run["seconds"], batch=cfg["batch"],
                prompt=cfg["input_hash"], schedule=run["schedule"], start=run["start"],
                config=ident(cfg), weights=run["weights"], ten=run["ten"], history=run["history"],
                bound_digest=first["bound_digest"], forward=ident(first), reverse=ident(second),
                min_carry=first["carry_min"], error=first["error"]))
        for k in ("histories", "trials"):
            raw[k].extend(dict(**cookie, **r) for r in first[k])
        for v in steps:
            if v["step"] in (1, 100, 110, 512, 1024, 1536, 2048):
                raw["trace"].append(dict(**cookie, **v))
    return raw


def read(name):
    with (rl.rc.DATA / ("rowload_"+name+"_001.csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def group(rows):
    d = defaultdict(list)
    for r in rows:
        d[int(r["seed"]), r["mode"]].append(
            {k: (int(str(v)) if str(v).lstrip("-").isdigit() else v)
             for k, v in r.items() if k not in ("seed", "mode")})
    assert set(d) == set(KEYS)
    return d


def decisions(trials, histories):
    assert [(v["pair"], v["side"], v["role"]) for v in trials] == list(rl.rc.CELLS)
    assert [(v["pair"], v["side"]) for v in histories] == list(product(range(48), range(2)))
    for k in HEADS:
        for r in trials:
            assert 0 <= r[k+"_h"]-r[k+"_l"] <= 500
            if k != "pos":
                assert r[k] in (0, 1)
                assert not (r[k] and r[k+"_h"] < -EPS)
    for j, h in enumerate(histories):
        parts = trials[3*j:3*j+3]
        low = [v["old_l"]/UNIT for v in parts]
        high = [v["gap_h"]/UNIT for v in parts]
        bounds = rl.one(low, high)
        for cutoff, b in zip(rl.CUTS, bounds):
            assert b == h["lower"+str(cutoff)] <= h["actual"+str(cutoff)] <= 32
        assert all(h["actual"+str(a)] >= h["actual"+str(b)] for a, b in
                   zip(rl.CUTS, rl.CUTS[1:]))
        for L, U in rl.strict_pairs(low, high):
            assert rl.rc.replacement(float(L), float(U), error=.01) <= float(h["max_write"])+1e-10
    loss = [r for r in trials if r["old_l"] > EPS and r["gap_h"] < -EPS]
    joint = sum(r["pos_l"] > EPS for r in loss)
    single = sum(r["pos_h"] < -EPS for r in loss)
    more = sum(r["lower25"] >= 2 for r in histories)
    n = sum(r["old_l"] > EPS for r in trials)
    out = dict(initial=n, gap=sum(r["gap_l"] > EPS for r in trials), losses=len(loss),
               position_rescue=joint, position_excluded=single, position_unclear=len(loss)-joint-single,
               two_rows=more, three_rows=sum(h["lower25"] == 3 for h in histories),
               actual_two=sum(h["actual25"] >= 2 for h in histories),
               actual_med=median(h["actual25"] for h in histories),
               lower_med=median(h["lower25"] for h in histories),
               near=sum(r["scaled_near"] for r in trials),
               passed=int(n >= N//2 and len(loss) >= 48 and more >= 12))
    for tag in ("old", "faded", "gap", "plain", "ask", "delay", "delay_faded",
                "delay_without_gap", "ask_with_plain"):
        assert all(z[tag] in (0, 1) for z in trials)
        out[tag+"_hit"] = sum(z[tag] for z in trials)
    assert out["delay_without_gap_hit"] == out["plain_hit"]
    return out


def stats(raw):
    t = {k: group(v) for k, v in raw.items()}
    out = defaultdict(list)
    for i, m in KEYS:
        f, = t["fits"][i, m]
        assert f["steps"] == 2048 and f["batch"] == 24
        assert f["forward"] == f["reverse"] and float(f["min_carry"]) > 0
        assert float(f["error"]) + 1e-10 < float(rl.SLACK)
        assert [v["step"] for v in t["trace"][i, m]] == [1,100,110,512,1024,1536,2048]
        if m == "local":
            alt, = t["fits"][i, "both"]
            assert all(f[k] == alt[k] for k in ("start", "schedule", "prompt", "parameters"))
        trials = t["trials"][i, m]
        histories = t["histories"][i, m]
        info = dict(mode=m, seed=i)
        out["open"].append(dict(**info, **decisions(trials, histories)))
        for cut in rl.CUTS:
            a = [h["lower"+str(cut)] for h in histories]
            b = [h["actual"+str(cut)] for h in histories]
            out["calibration"].append(dict(**info, cutoff=cut,
                nonzero=sum(z > 0 for z in a), lower_total=sum(a), actual_total=sum(b),
                minimum_gap=min(v-u for u, v in zip(a, b)), matches=sum(u == v for u, v in zip(a, b))))
        for k in SCORES:
            pred = [r[k] for r in trials]
            perm = [r[k+"_permit"] for r in trials]
            early = [r[k+"_early"] for r in trials]
            safe = [a and b for a, b in zip(pred, perm)]
            viable = [r[k+"_l"] > EPS for r in trials]
            out["action"].append(dict(**info, panel=k, correct=sum(pred), eligible=sum(viable),
                reachable_misses=sum(not p and v for p, v in zip(pred, viable)),
                excluded_misses=sum(not r[k] and r[k+"_h"] < -EPS for r in trials),
                permission=sum(perm), early=sum(early), joint=sum(safe),
                groups=rl.rc.n_groups(safe)))
        for a, b in (("delay", "delay_without_gap"), ("delay", "delay_faded"),
                     ("ask", "ask_with_plain"), ("faded", "old"), ("gap", "faded")):
            out["contrasts"].append(dict(**info, original=a, change=b,
                   both=sum(r[a] and r[b] for r in trials),
                   repaired=sum(not r[a] and r[b] for r in trials),
                   spoiled=sum(r[a] and not r[b] for r in trials),
                   neither=sum(not r[a] and not r[b] for r in trials)))
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    tables = collect(args.from_run) if args.from_run else {
        k: read(k) for k in ("fits", "trials", "histories", "trace")}
    derived = stats(tables)
    if args.from_run:
        for name, data in tables.items():
            if name == "fits" and not args.write:
                # Measured time must never be an exact-reproduction gate.
                for old, new in zip(read(name), data, strict=True):
                    assert old.keys() == new.keys()
                    for k in new:
                        if k != "seconds":
                            assert old[k] == str(new[k]), k
            else:
                rl.csv_file(data, rl.rc.DATA / f"rowload_{name}_001.csv", args.write)
    for name, data in derived.items():
        rl.csv_file(data, rl.rc.DATA / f"rowload_{name}_001.csv", args.write)


if __name__ == "__main__":
    main()
