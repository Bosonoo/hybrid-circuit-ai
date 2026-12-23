"""Verify the interaction gates and compare full answers to WICKERR."""
from pathlib import Path
import sys
import argparse
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import salter_totals as t
from test_wickerr_public import load as previous
import csv


def load(k):
    rows=[]
    for i,path in enumerate(sorted((Path(__file__).resolve().parent/"metrics").glob("salter_"+k+"_[0-9][0-9].csv")),1):
        assert path.name.endswith(f"_{i:02d}.csv")
        with path.open(encoding="utf8",newline="")as f:
            a=[{n:(int(v)if v.lstrip("-").isdigit()and 0<len(v)<=8 else v)for n,v in x.items()}for x in csv.DictReader(f)]
        assert 0<len(a)<=1800
        rows.extend(a)
    return rows


def test():
    assert not sys.flags.optimize
    stash=defaultdict(list)
    def key(z):return z["seed"],z["course"],z["arm"]
    old={(*key(z),z["panel"],z["j"]):z["record"]for z in previous("receipts")if z["mode"]=="ordinary"}
    by=defaultdict(list)
    for z in load("receipts"):
        by[key(z)].append(z)
        if z["mode"]=="full"and z["panel"]in t.TESTS:
            assert old[(*key(z),z["panel"],z["j"])]==z["raw"]
    runs=load("runs")
    assert runs and len(by)==len(runs)
    for run in runs:
        i,c,a=key(run)
        assert i in (1,2,3) and c in t.COURSE and a in t.ARMS
        group=by.pop(key(run))
        assert len(group)==run["unique"]
        t.summary(stash,dict(seed=i,course=c,arm=a),group)
    for k in ("panels","factorial","effects","decision"):assert stash[k]==load(k),k
    print("SALTER",len(runs),"fits",len(old),"prior full records",sum(z["primary"]for z in stash["decision"]),"candidates")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--public",action="store_true",required=True)
    cli.parse_args()
    test()
