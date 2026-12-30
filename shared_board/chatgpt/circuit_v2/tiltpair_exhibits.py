"""Extend the nine TILTCUT tables with the event-specific trial."""
from fractions import Fraction as F
from math import prod
from pathlib import Path
import argparse
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import tiltcut_exhibits as base
from tiltpair import NEW


def second(sizes):
    """Uniform product bracket by grouping the two top choices at one site.
    Independent derivative sign in exp(b) after clearing powers.
    """
    poly=[1]
    for i,m in enumerate(sorted(sizes)):
        good=2 if i==0 else 1
        poly=[(m-good)*a+good*b for a,b in zip(poly+[0],[0]+poly)]
    k=len(sizes)
    assert sum(poly)==prod(sizes) and poly[k]==2

    def sign(v):
        return sum((j-k+1)*a*v**j for j,a in enumerate(poly))
    a,b=F(1),F(1)
    if sign(a)<0:
        while sign(b)<0:
            b*=2
        for _ in range(64):
            mid=(a+b)/2
            if sign(mid)<0:
                a=mid
            else:
                b=mid
    def decreasing(u):
        return sum(c*u**(j-k+1)/2 for j,c in enumerate(poly[:-1]))
    return decreasing(b)+a,decreasing(a)+a


def collect():
    out=base.collect()
    old={r["grid"]:r for r in base.rows("mass")}
    data=base.rows("pair")
    assert len(data)==14
    check,fresh=[],[]
    for r in data:
        tag=r["grid"]
        assert 0<=r["projection_hits"]<=r["cuts"]
        assert r["at_bound"]<=r["multiple"]-r["three"]
        if tag in old:
            a=old[tag]
            for name in ("sites","words","assignments","polynomials","cuts",
                         "distinct_cuts","multiple","multiple_hi_ppm","multiple_lo_ppm"):
                assert a["points" if name=="words" else name]==r[name]
            assert a["projection_ties"]==r["rectangles"]
            if tag=="A":
                assert r["bound_hi_ppm"]==-1
                continue
            check.append([tag,*[base.fmt(r[j]) for j in
                           ("rectangles","projection_hits","at_bound")],
                           base.lower(r,"bound_"),base.lower(r,"multiple_")])
        else:
            labels=NEW[tag]
            lo,hi=second(labels)
            assert r["bound_lo_ppm"]<=lo*10**6<=hi*10**6<=r["bound_hi_ppm"]
            assert r["three_hi_ppm"]<r["bound_lo_ppm"]
            assert r["multiple_lo_ppm"]<=r["bound_hi_ppm"]
            assert r["multiple_hi_ppm"]>=r["bound_lo_ppm"]
            assert r["at_bound"]>=1
            assert r["assignments"]==prod(m*(m+1)//2 for m in labels)
            fresh.append([tag,"×".join(map(str,labels)),*[base.fmt(r[j]) for j in
                          ("cuts","multiple","at_bound")],base.lower(r,"bound_"),
                          base.lower(r,"three_")])
    out.update(pair_old=check,pair_fresh=fresh)
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    tab=collect()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        tables={k:v["data"] for k,v in figs.items() if "heads" in v}
        assert tables==tab and figs["shellratio"]["rows"]==tab["single"]
        print(len(tab),"tables and normalized series match source measurements")
    else:
        print(json.dumps(tab))
