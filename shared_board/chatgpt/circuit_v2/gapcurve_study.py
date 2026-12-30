"""Build public arithmetic certificates for five retrospective extrema.

Two numeric traversals are required. gapcurve_proof.py independently checks
the resulting small rational tables, with no call to a model or LP solver.
"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from math import gcd,isqrt
from pathlib import Path
from functools import reduce
import shutil
import sys
import time
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import gapcurve_cover as gc
from gapcurve import study,OPEN,family


def encode(vals):
    return "v"+".".join(str(int(x)) for x in vals)


def decision(i,cols,hs,reverse,check):
    H = tuple(map(max,zip(*hs)))
    a,b,c,low,j,k = gc.law(i)
    paths,lower,spans = [],[],[]
    grid = {h:family(cols,h,reverse,check) for h in (hs[::-1] if reverse else hs)}
    all_v = [grid[h] for h in hs]
    edges = [gc.edge_list(g,h) for g,h in zip(all_v,hs)]
    knots = sorted({low,F(1)}|{x for g in all_v for x,_,_ in g if x>low})
    for l,r in zip(knots,knots[1:]):
        check()
        choices = [gc.columns_on(g,e,l,r) for g,e in zip(all_v,edges)]
        ok,trace = gc.cover(i,H,l,r,choices,check)
        assert ok
        sec = dict(idx=i,left=l,right=r)
        enum = [{x:z for z,x in enumerate(g)} for g in choices]
        for tag,prefix,proof in trace:
            arm = encode([enum[q][d] for q,d in prefix])
            if tag=="branch":
                line = dict(branch=proof,weights="none")
            else:
                assert tag=="finish"
                vec = proof[1]
                scale = reduce(gcd,vec)
                line = dict(branch=-1,weights=encode(v//scale for v in vec))
            paths.append(dict(**sec,arm=arm,**line))
        if l==low and i!=35:
            project=gc.lower(i,H,l,r,choices)
            assert all(d is not None for d in project)
            for q,d in enumerate(project):
                lower.append(dict(**sec,word=q,segment=enum[q][d]))
        spans.append(dict(**sec,front=encode(map(len,choices)),nodes=len(trace),
                          leaves=sum(t=="finish" for t,_,_ in trace),
                          geometry=sha256(repr(choices).encode("ascii")).hexdigest()))
    # Isolate root of 4P(t)-Q(t) by integer square roots. At 35 the
    # upper bound equals the diagonal everywhere, hence the gap is zero.
    if a:
        d = (c-4*b)**2 + 16*a
        assert isqrt(d)**2 < d
        n = 10**12
        x = isqrt(n*n*d)
        t0,t1 = (F(n*(c-4*b)+s,8*a*n) for s in (x,x+1))
        assert low<t0<t1<knots[1]
        g0,g1 = (t/(1+t)-F(1,5) for t in (t0,t1))
        assert int(g0*n)==int(g1*n)
        interval = (int(g0*n),int(g1*n)+1)
        assert g0>0
    else:
        d = 0
        interval = (0,0)
    result = dict(idx=i,pair=i//3,role=i%3,a=a,b=b,c=c,begin=low,j=j,k=k,
                  radical=d,lower_ppt=interval[0],upper_ppt=interval[1],
                  vertices=sum(map(len,all_v)),edges=sum(map(len,edges)),spans=len(spans),
                  nodes=len(paths),leaves=sum(v["leaves"] for v in spans))
    return result,spans,paths,lower


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    assert not (args.reverse and args.write)
    study.setup()
    start = time.monotonic()

    def check():
        if time.monotonic()-start>1700:
            raise RuntimeError("computation cutoff")
    previous = [r for r in study.read("losspack_bounds") if r["closed"]=="0"]
    assert all(r["mu"]=="1/4" for r in previous)
    assert [3*int(r["pair"])+int(r["role"])for r in previous]==list(OPEN)
    tests = list(study.cases())
    data = {}
    for i,(cols,hs),_ in (tests[::-1] if args.reverse else tests):
        if i not in OPEN:
            continue
        if args.write:
            assert shutil.disk_usage(HERE).free > 17*2**30+100*2**20
        data[i] = decision(i,cols,hs,args.reverse,check)
        print(data[i][0],flush=True)
    for o,row in zip(previous,(data[i][0] for i in OPEN),strict=True):
        if row["idx"]!=35:
            assert F(o["lower"])<F(row["lower_ppt"],10**12)
            assert F(row["upper_ppt"],10**12)<=F(o["high"])
        else:
            assert F(o["lower"])==row["upper_ppt"]==0
    for k,kind in enumerate(("extrema","spans","paths","lower")):
        body = ([data[i][0] for i in OPEN] if k==0 else
                [v for i in OPEN for v in data[i][k]])
        study.csv_file(body,HERE/("metrics/gapcurve_"+kind+"_001.csv"),args.write)
    check()
    print("elapsed",round(time.monotonic()-start,3))


if __name__=="__main__":
    main()
