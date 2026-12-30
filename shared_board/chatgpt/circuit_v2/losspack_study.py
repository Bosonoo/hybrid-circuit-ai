"""Continuous-gap follow-up. Rebuild the entire comparison from word lists."""
from fractions import Fraction as F
from pathlib import Path
from statistics import median
import argparse
import time
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sourcehull_study import setup,unpack,read,csv_file
import losspack as lp


def cases():
    raw = read("sourcehull_inputs")
    previous = read("budgetread_bounds")
    assert len(raw) == 144 and len(previous) == 576
    for i,r in enumerate(raw):
        assert (int(r["pair"]),int(r["role"])) == (i//3,i%3)
        old = [t for t in previous if (r["pair"],r["role"])==(t["pair"],t["role"])]
        prior = {}
        for m in (F(1,4),F(1,2)):
            group = sorted((t for t in old if F(t["mu"]) == m),key=lambda t:int(t["b"]))
            assert [int(t["b"]) for t in group] == [1,2]
            prior[m] = (max(F(t["gap"]) for t in group),
                        max(F(t["high_witness"])-F(t["low"]) for t in group))
        yield i,lp.sh.encode(unpack(r["previous"]),unpack(r["current"])),prior


def rows(i,study,prior,reverse=False,check=lambda:None,detail=False):
    points,p = lp.bounds(*study,check=check,reverse=reverse)
    if detail:
        print("old and harms",study)
        print("p",p)
    for r in points:
        m = r["mu"]
        prev,actual = prior[m]
        assert prev<=actual<=r["high"]
        inject = max(actual,r["low"])
        if detail:
            print("data",r)
            for j,h in enumerate(study[1]):
                cost,coef,_,_ = lp.solve_row(study[0],h,p,m)
                print("harm",j,"price",cost,"divide by common b",r["b"],"coefficients",coef)
        yield dict(pair=i//3,role=i%3,**r,prior=prev,prior_actual=actual,lower=inject,
                   closed=int(inject==r["high"]),improved=int(inject>prev),
                   over_witness=int(inject>actual))


def aggregate(records):
    out = []
    for m in (F(1,4),F(1,2)):
        sub = [r for r in records if r["mu"] == m]
        assert len(sub) == 144
        count = {k:sum(r[k] for r in sub) for k in
                 ("bounded","vertices","alternatives","search","tangent_nodes",
                  "sharp","attainable","equal","closed","improved","over_witness")}
        lower = [r["lower"] for r in sub]
        upper = [r["high"] for r in sub]
        out.append(dict(mu=m,pairs=len(sub),**count,minimum=min(lower),median=median(lower),
                        maximum=max(lower),max_upper=max(upper),exact_gate=int(count["equal"]>=72),
                        improvement_gate=int(count["improved"]>=12) if m==F(1,4) else "na"))
    return out


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--example",type=int,help="3 times the account plus the original role")
    opt = cli.parse_args()
    assert not opt.write or (opt.example is None and not opt.reverse)
    setup()
    start = time.monotonic()

    def check():
        if time.monotonic()-start > 5300:
            raise RuntimeError("time cutoff")
    deck = list(cases())
    if opt.example is not None:
        assert 0 <= opt.example < len(deck)
        list(rows(*deck[opt.example],reverse=opt.reverse,check=check,detail=True))
        return
    records = []
    for case in (deck[::-1] if opt.reverse else deck):
        if opt.write:
            assert shutil.disk_usage(HERE).free >= 17*2**30 + 100*2**20
        records.extend(rows(*case,reverse=opt.reverse,check=check))
        if len(records)%24 == 0:
            print("checked",len(records)//2,round(time.monotonic()-start,3),flush=True)
    records.sort(key=lambda r:(r["pair"],r["role"],r["mu"]))
    summary = aggregate(records)
    check()
    for name,data in (("bounds",records),("summary",summary)):
        csv_file(data,HERE/("metrics/losspack_"+name+"_001.csv"),opt.write)
    for row in summary:
        print(row)
    print("elapsed",round(time.monotonic()-start,3))


if __name__=="__main__":
    main()
