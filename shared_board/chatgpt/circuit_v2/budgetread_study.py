"""Reproduce BUDGETREAD from public word codes. No model or external data."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sourcehull_study import setup, unpack, read, csv_file
from budgetread import prepare, solve
from sourcehull import encode


def problems(old, new, reverse=False, check=lambda: None, detail=False):
    cols, harms = encode(old, new)
    levels = (F(1,4),F(1,2))
    results = {}
    for b in ((2,1) if reverse else (1,2)):
        groups, info = prepare(cols, harms, b, check, reverse)
        for m in (levels[::-1] if reverse else levels):
            check()
            row, proof = solve(cols, harms, b, groups, m, check=check)
            results[m,b] = dict(**row,**info)
            if detail:
                print("old columns in sorted order",old)
                print("incoming in sorted order",new)
                print("C columns",cols)
                print("harms",harms)
                print("result",row)
                print("u, t, lifts, static proof, inverse margin proof, prices and proofs",proof)
    for m in levels:
        assert F(results[m,1]["low"]) >= F(results[m,2]["low"])
    for b in (1,2):
        assert F(results[levels[0],b]["low"]) <= F(results[levels[1],b]["low"])
    return [results[k] for k in sorted(results)]


def aggregate(cards):
    output = []
    for m in ("1/4", "1/2"):
        for b in (1,2):
            group = [r for r in cards if r["mu"] == m and r["b"] == b]
            assert len(group) == 144
            assert len({(r["pair"],r["role"]) for r in group}) == len(group)
            gaps = sorted(F(r["gap"]) for r in group)
            output.append(dict(mu=m, b=b, theta=group[0]["theta"], pairs=len(group),
                zeros=gaps.count(0), positive=sum(r["positive"] for r in group),
                tenth=sum(r["tenth"] for r in group), full=sum(r["full"] for r in group),
                minimum=str(gaps[0]), median=str((gaps[71]+gaps[72])/2),
                maximum=str(gaps[-1]), distinct=len(set(gaps)),
                excess_witness=sum(F(r["high_witness"])>F(r["theta"]) for r in group),
                nodes=sum(r["nodes"] for r in group), peak=max(r["nodes"] for r in group)))
    assert output[-1]["zeros"] == 144
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--example",type=int,help="individual input index = 3*pair+role")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert not (args.write and args.example is not None)
    setup()
    st = time.monotonic()

    def check():
        if time.monotonic()-st > 7100:
            raise RuntimeError("time cutoff")
    raw = read("sourcehull_inputs")
    baseline = read("sourcehull_costs")
    assert len(raw) == len(baseline) == 144
    if args.example is not None:
        assert 0 <= args.example < len(raw)
        r = raw[args.example]
        problems(unpack(r["previous"]),unpack(r["current"]),args.reverse,check,True)
        return
    out = []
    indices = list(range(len(raw)))
    for i in (indices[::-1] if args.reverse else indices):
        if args.write:
            assert shutil.disk_usage(HERE).free > 17*2**30 + 100*2**20
        r, t = raw[i], baseline[i]
        assert r["pair"] == t["pair"] and r["role"] == t["role"]
        assert (int(r["pair"]),int(r["role"])) == (i//3,i%3)
        for row in problems(unpack(r["previous"]),unpack(r["current"]),args.reverse,check):
            if t["factor"] != "inf":
                assert F(row["high_witness"])/F(row["low"]) <= F(t["factor"])
            out.append(dict(pair=i//3,role=i%3,**row))
        if len(out)%48 == 0:
            print("evaluated",len(out)//4,round(time.monotonic()-st,3),flush=True)
    out.sort(key=lambda r:(r["pair"],r["role"],F(r["mu"]),r["b"]))
    check()
    scores = aggregate(out)
    csv_file(out,HERE/"metrics/budgetread_bounds_001.csv",args.write)
    csv_file(scores,HERE/"metrics/budgetread_summary_001.csv",args.write)
    for row in scores:
        print(row)
    print("elapsed",round(time.monotonic()-st,3),flush=True)


if __name__ == "__main__":
    main()
