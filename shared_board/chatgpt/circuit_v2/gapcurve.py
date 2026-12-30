"""GAPCURVE. Explore the five unresolved LOSSPACK cases."""
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import losspack_study as study
from losspack import sh

OPEN = (5,34,35,107,141)
FLOOR = F(1,4)


def family(columns, h, reverse=False, check=lambda:None):
    # Joint vertices in (a,t), t in [1/4,1], t*h <= Ca, a>=0, sum a <= 1.
    # h has a positive coordinate so the lower model implies t<=1.
    assert max(h)==1
    aug = tuple((*c,0,-1) for c in columns)
    aug += ((*(-x for x in h),4,0),(1,)*(len(h)+2))
    demand = (0,)*len(h)+(1,-1)
    original = sh.vertices(aug,demand,check,reverse)
    table = []
    for v in original:
        if v[-2]:
            continue
        t = F(v[-3],v[-1])
        d = tuple(F(sh.dot(u,v[:-3]),v[-1]) for u in zip(*columns))
        assert FLOOR <= t <= 1 and sum(v[:-3]) <= v[-1]
        assert all(x>=t*y for x,y in zip(d,h))
        table.append((t,d,(*v[:-3],v[-1])))
    return table


def at(columns,h,t):
    # Direct vertices of a single slice. Independent of interpolation.
    t = F(t)
    aug = tuple((*(q*t.denominator for q in c),-1) for c in columns)
    basis = sh.vertices((*aug, (1,)*(len(h)+1)), (*(t.numerator*y for y in h),-1))
    entries = {}
    for v in basis:
        if v[-2]:
            continue
        d = tuple(F(sh.dot(z,v[:-2]),v[-1]) for z in zip(*columns))
        entries.setdefault(d,(*v[:-2],v[-1]))
    return {d:entries[d] for d in sh.minimal(entries)}


def point(cols,hs,t):
    H = tuple(map(max,zip(*hs)))
    groups = [at(cols,h,t) for h in hs]+[{(FLOOR,)*len(H):None}]
    simple = tuple(tuple(min(line) for line in zip(*g)) for g in groups)
    cheap = sh.price(simple,H)
    value,(u,v,choice),stats,log = sh.supremum(groups,H)
    assert value <= cheap[0] <= 4
    return value, t/(1+t)-1/(1+value), cheap[0], u,v,choice,stats[0],log


if __name__=="__main__":
    study.setup()
    for i,(cols,hs),prior in study.cases():
        if i in OPEN:
            regions = [family(cols,h) for h in hs]
            print(i,sorted({t for v in regions for t,_,_ in v}),[len(v) for v in regions],flush=True)
            for t in [F(j,16) for j in range(5,15)]:
                price,gap,b,u,v,_,n,_ = point(cols,hs,t)
                print(" t",str(t),str(price),str(gap),round(float(gap),5),str(b),n,
                      [(j,a) for j,a in enumerate(u) if a],v,flush=True)
