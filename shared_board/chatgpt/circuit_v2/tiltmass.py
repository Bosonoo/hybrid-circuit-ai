"""TILTMASS. Exact weighted products. Assertions required. No network or datasets."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import prod
from pathlib import Path
import argparse
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tiltcut import interval, ppm
from tiltcut_check import report


WEIGHTS={
    "A": ((1,2,4),),
    "B": ((1,1),(1,1)),
    "C": ((1,2),(1,3)),
    "D": ((1,2,3),(1,1),(1,4)),
    "E": ((2,3),(2,5,5),(1,1,1,1)),
    "F": ((3,4),(2,3),(1,3),(1,1)),
    "G": ((1,1,1),(1,1,1),(1,1,1)),
    "H": ((3,5,7),(2,3),(2,3),(2,5)),
}


def choices(w):
    return [a for a in product(range(3),repeat=len(w)) if min(a)==0]


def base(w):
    return [(x,prod(a[j] for a,j in zip(w,x,strict=True)))
            for x in product(*(range(len(a)) for a in w))]


def weightspectrum(points,s):
    return [(x,j,sum(row[h] for row,h in zip(s,x,strict=True))) for x,j in points]


def scores(seq):
    total=Counter()
    for _,j,d in seq:
        total[d]+=j
    return tuple(sorted(total.items()))


def optimum(w,precision=60):
    """Direct monotone derivative bracket in z in (0,1], no spectrum needed."""
    terms=[(min(a),sum(a)-min(a)) for a in w]
    if len(terms)==1:
        a,b=terms[0]
        return F(1),F(1),F(a+b,a),F(a+b,a)
    U=2**precision

    def sign(x):
        # sum w_i*x/(1+w_i*x) - 1, after clearing the denominator
        parts=[a*U+b*x for a,b in terms]
        all_terms=prod(parts)
        return sum(b*x*(all_terms//p) for (a,b),p in zip(terms,parts,strict=True))-all_terms

    lo,hi=0,U
    assert sign(lo)<0<=sign(hi)
    while hi-lo>1:
        mid=(lo+hi)//2
        if sign(mid)<0:
            lo=mid
        else:
            hi=mid
    if sign(hi)==0:
        lo=hi
    assert lo and sign(lo)<=0<=sign(hi)
    l,h=F(lo,U),F(hi,U)
    fun=lambda z:prod(1+z*F(b,a) for a,b in terms)
    return l,h,fun(l)/h,min(fun(l)/l,fun(h)/h)


def least_tuple(w):
    return tuple(tuple(int(j==a.index(min(a))) for j,_ in enumerate(a)) for a in w)


def equal_case(w,s,t):
    """A unique rare maximum per site and a common gap down to all other scores."""
    gaps=set()
    for a,r in zip(w,s,strict=True):
        if r.count(max(r))!=1 or a[r.index(max(r))]!=min(a):
            return False
        gaps.update(max(r)-n for n in r if n!=max(r))
    return len(gaps)==1 and sum(max(r) for r in s)-min(gaps)==t


def fiber_test(seq,w,t):
    """Test projection and occupied-fiber steps at exp(b)=2. Cut is open at t."""
    k=len(w)
    above=[(x,n) for x,n,d in seq if d>t]
    u=sum(n for _,n in above)
    tilted=sum(n*2**d for _,n,d in seq if d>t)
    total=sum(n*2**d for _,n,d in seq)
    p0num=prod(min(a) for a in w)
    projected=1
    many=0
    deficit=F(0)
    for i,site in enumerate(w):
        mass=defaultdict(int)
        atoms=Counter()
        for x,n in above:
            key=x[:i]+x[i+1:]
            atoms[key]+=1
            mass[key]+=site[x[i]]
        proj_n=proj_t=0
        for x,n,d in seq:
            if x[:i]+x[i+1:] in mass:
                proj_n+=n
                proj_t+=n*2**d
        assert 0<=proj_t-tilted<=(proj_n-u)*2**t
        assert proj_n*min(site)<=u*sum(site)
        projected*=proj_t
        # Compute once per word and once per fiber, grouping in another order.
        inv=F(0)
        mult=0
        for x,n in above:
            key=x[:i]+x[i+1:]
            inv+=F(n,mass[key])
            mult+=n*(atoms[key]>1)
        tally=outside=0
        for key,m in mass.items():
            jf=prod(a[j] for a,j in zip(w[:i]+w[i+1:],key,strict=True))
            tally+=jf*m
            outside+=jf*(sum(site)-m)
        assert tally==u and inv*sum(site)==proj_n==outside+u
        many+=mult
        deficit+=u-min(site)*inv
    assert many+u-len(above)*p0num<=2*deficit
    assert projected>=tilted**(k-1)*total
    return int(projected==tilted**(k-1)*total)


@lru_cache(maxsize=16384)
def cut_bounds(poly,t):
    return interval(poly,t,51)


def evaluate(name,w,reverse):
    k=len(w)
    points=base(w)
    if reverse:
        points.reverse()
    total=prod(sum(site) for site in w)
    p0=prod(min(site) for site in w)
    assert sum(n for _,n in points)==total
    zlo,zhi,Rlo,Rhi=optimum(w)
    s=least_tuple(w)
    witness=scores(weightspectrum(points,s))
    assert len(witness)==k+1 and witness[-1]==(k,p0)
    # This second bracket uses exp(b), the reciprocal of z.
    low,high=interval(witness,k-1,56)
    assert low<=Rhi and high>=Rlo and high-low<F(1,10**10)
    assert Rhi-Rlo<F(1,10**10)
    grid=list(product(*(choices(a) for a in w)))
    if reverse:
        grid.reverse()
    patterns=Counter()
    spectrum=Counter()
    proj_ties=ties=constant=plural=0
    many_low=many_high=F(0)
    best_fixed_low=best_fixed_high=F(0)
    for s in grid:
        seq=weightspectrum(points,s)
        p=scores(seq)
        assert sum(j for _,j in p)==total
        patterns[p]+=1
        constant+=len(p)==1
        cuts=p[:-1]
        for t,_ in (cuts[::-1] if reverse else cuts):
            spectrum[p,t]+=1
            proj_ties+=fiber_test(seq,w,t)
            active=[n for _,n,d in seq if d>t]
            u=sum(active)
            assert 0<p0<=u<total
            lb,ub=cut_bounds(p,t)
            if k>1:
                if equal_case(w,s,t):
                    # Positive affine scaling leaves the optimum invariant.
                    assert len(active)==1 and p0==u and lb<=Rhi and ub>=Rlo
                    gap=t-p[0][0] if k==2 else p[1][0]-p[0][0]
                    assert p==tuple((gap*i,n) for i,n in witness)
                    ties+=1
                else:
                    # Either certify strict inequality from the bracket
                    # or stop and retain this failed certificate.
                    assert ub*(1+zhi*F(u-p0,k*u))<Rlo,(name,p,t,lb,ub)
            else:
                assert ub<=Rlo
                ties+=lb==Rhi
            if len(active)>=2:
                plural+=1
                many_low,many_high=max(many_low,lb),max(many_high,ub)
            best_fixed_low,best_fixed_high=max(best_fixed_low,lb),max(best_fixed_high,ub)
    assert constant==1 and sum(patterns.values())==len(grid)
    assert sum((len(p)-1)*n for p,n in patterns.items())==sum(spectrum.values())
    assert len(grid)==prod(3**len(a)-2**len(a) for a in w)
    assert best_fixed_low<=Rhi and best_fixed_high>=Rlo and ties>0
    assert 0<plural<sum(spectrum.values()) and many_high<Rlo
    # Use the upper z endpoint for a lower bound on the best two-point ceiling.
    hlo=Rlo/(1+zhi/(2*k)) if k>=2 else Rlo/2
    hhi=Rhi/(1+zlo/(2*k)) if k>=2 else Rhi/2
    assert many_high<=hlo
    out=dict(grid=name,sites=k,points=len(points),mass=p0,total=total,
             assignments=len(grid),polynomials=len(patterns),constant=constant,
             cuts=sum(spectrum.values()),distinct_cuts=len(spectrum),
             projection_ties=proj_ties,optimal=ties,multiple=plural)
    for key,pair in (
            ("z",(zlo,zhi)),("R",(Rlo,Rhi)),("ceiling",(hlo,hhi)),
            ("multiple",(many_low,many_high))):
        lo,hi=ppm(*pair)
        assert 0<=hi-lo<=2
        out[key+"_lo_ppm"]=lo
        out[key+"_hi_ppm"]=hi
    return out


def run(reverse=False,write=False):
    trials=list(WEIGHTS.items())
    start=time.monotonic()
    rows=[]
    for n,w in (trials[::-1] if reverse else trials):
        r=evaluate(n,w,reverse)
        rows.append(r)
        print(n,r["cuts"],r["optimal"],r["R_lo_ppm"],r["multiple_hi_ppm"],flush=True)
    print("time",round(time.monotonic()-start,3))
    report("mass",rows,("grid",),write)
    print("sum", {k:sum(r[k] for r in rows)
                  for k in ("assignments","polynomials","cuts","distinct_cuts",
                            "projection_ties","optimal","multiple")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    run(a.reverse,a.write)
