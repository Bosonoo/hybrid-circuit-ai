"""TILTFORK. The two-word factor at nonuniform symbol probabilities.

No optimizer dependency. See TILTFORK_PROOF.md. Use Python with assertions.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import isqrt, prod, lcm
from pathlib import Path
import argparse
import csv
import hashlib
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tiltsplit import (WEIGHTS, NEW, PLUS, base, settings, weightspectrum,
                       scores, ppm, optimum, raw, exact_box, pair_data, report)
from tiltpair import restricted

ADDED = {
    "R": ((1,1,98),(1,9)),
    "S": ((1,2,97),(1,8)),
    "T": ((1,99),)*3,
    "U": ((1,9),(1,2),(1,7),(1,1,98)),
    "V": ((1,2,3,11),(5,1,2),(2,7)),
    "W": ((1,3,19),(1,1,11),(7,9,10)),
    "X": ((1,9),(1,10),(2,15),(3,7),(1,4)),
}


def odds(w):
    return tuple(F(sum(a), min(a)) - 1 for a in w)


def candidates(w):
    """Change exactly one site's success mass, retaining whole symbols."""
    a = odds(w)
    return tuple(tuple(sorted(a[:i]+(F(sum(v),sum(sorted(v)[:2]))-1,)+a[i+1:]))
                 for i,v in enumerate(w))


@lru_cache(maxsize=16384)
def factor(u):
    """Enclose B(u). Resolve exact rational crossings on two sites."""
    L,U = optimum(u)
    if len(u)==2 and prod(u)>1:
        v = prod(u)
        n, d = isqrt(v.numerator), isqrt(v.denominator)
        if n*n==v.numerator and d*d==v.denominator:
            x = sum(u) + 2*F(n,d)
            assert L<=x<=U
            return x,x
    return L,U


def envelope(forms):
    bounds = tuple(factor(item) for item in forms)
    low = max(a for a,_ in bounds)
    high = max(b for _,b in bounds)
    keep = frozenset(o for o,(_,b) in zip(forms,bounds,strict=True) if b>=low)
    if len(keep)>1:
        assert low==high and all(factor(item)==(low,low) for item in keep)
    return low,high,keep


def poly(coeffs):
    out = [F(1)]
    for c in coeffs:
        assert c>=0
        out = [a+b*c for a,b in zip(out+[0],[0]+out,strict=True)]
    return tuple(out)


def tree(w, hits, v0, reverse=False):
    """Construct every path from the original weights and event alone.

    The two returned envelopes differ only at a clipped root. Each vector
    (a0,...,ak) encodes sum ai*v**i before division by v.
    """
    assert len(hits)>=3
    rank = sorted(range(len(w)), key=lambda i:F(min(w[i]),sum(w[i])))
    ordinary = odds(w)

    def go(ids, selected, top):
        if len(selected)==1:
            return [(poly([ordinary[j] for j in ids]),F(1))]
        h = next(j for j in ids if len({x[j] for x,_ in selected})>=2)
        rem = [j for j in ids if j!=h]
        total = sum(n for _,n in selected)
        groups = {}
        for x,n in selected:
            groups.setdefault(x[h],[]).append((x,n))
        out = []
        for letter, choice in sorted(groups.items(),reverse=reverse):
            p = sum(n for _,n in choice)
            ratio = F(p*sum(w[h]),total*w[h][letter])
            coeff = max(F(0),ratio-1)
            assert coeff<ordinary[h]
            if len(choice)==1:
                y = choice[0][0]
                cap = sum(w[h][i] for i in groups)
                assert all(any(all(x[j]==y[j] for j in rem)
                               for x,_ in block) for block in groups.values())
                gamma = F(sum(n for x,n in selected if all(x[j]==y[j] for j in rem)),total)
                assert ratio==gamma*sum(w[h])/cap
                assert coeff<=F(sum(w[h]),sum(sorted(w[h])[:2]))-1
            disc = F(1)
            if top and len(choice)==1 and len(w[h])==2:
                assert coeff==0 and gamma<1
                disc = 1-v0*(1-gamma)
            for other,old in go(rem,choice,False):
                row = tuple(a+coeff*b for a,b in zip(other+(0,),(0,)+other,strict=True))
                assert old==1
                out.append((row,disc))
        return out

    paths = go(rank,hits,True)
    assert 1<len(paths)<=len(hits)
    return (tuple(sorted(set(a for a,d in paths))),
            tuple(sorted(set(tuple(v*d for v in a) for a,d in paths))),len(paths))


def numerators(polys):
    whole = lcm(*(x.denominator for f in polys for x in f))
    vals = tuple(tuple(int(x*whole) for x in f) for f in polys)
    return whole, vals


def at_integer(terms, n, d):
    """Upper envelope scaled by common denominator times d**(degree-1)*n."""
    degree = len(terms[0])-1
    coeff = [n**i*d**(degree-i) for i in range(degree+1)]
    return max(tuple(sum(a*b for a,b in zip(row,coeff,strict=True)) for row in terms))


def at(polys, v):
    den,terms = numerators(polys)
    n,d = v.numerator,v.denominator
    return F(at_integer(terms,n,d),den*d**(len(terms[0])-2)*n)


def feasible(polys, v0, limit):
    """Find and verify a rational witness below a specified level.

    A failure does not prove impossibility. Bisection uses only exact
    subgradient signs for finding a witness. Its score suffices for proof.
    """
    den,terms = numerators(polys)
    k = len(terms[0])-1
    d = 1<<64
    start = a = -(-v0.numerator*d//v0.denominator)
    b = d
    while a<b:
        n = (a+b)//2
        pw = tuple(n**j*d**(k-j) for j in range(k+1))
        def evaluate(row):
            u = [s*t for s,t in zip(pw,row,strict=True)]
            return sum(u),sum((j-1)*t for j,t in enumerate(u))
        if max(map(evaluate,terms))[1]>=0:
            b=n
        else:
            a=n+1
    value,v = min((F(at_integer(terms,n,d),den*n*d**(k-1)),F(n,d))
                  for n in (max(start,a-1),a,d))
    assert v0<=v<=1 and value==at(polys,v)
    return int(value<limit),value,v


def fixed_numbers(tag,w,rev,prior):
    points = base(w)
    grid = settings(tag,w)
    order = lambda t:t[::-1] if rev else t
    points = order(points)
    lower,upper,best = envelope(candidates(w))
    v0 = 1/(4*upper)
    # Track occurrences in the grids separately from distinct events.
    multi = triple = boxes = equal = above = cnt = unresolved = 0
    most = [F(0),F(0)]
    ratio3 = [F(0),F(0)]
    stops = {}
    probe = max_path = paths = uncertified = 0
    worst = F(0)
    for t in order(grid):
        seq = weightspectrum(points,t)
        spec = scores(seq)
        e_total = sum(n<<s for s,n in spec)
        for cut,_ in order(spec[:-1]):
            cnt += 1
            active = tuple((x,n) for x,n,s in seq if s>cut)
            q = len(active)
            if q==1:
                boxes+=1
                continue
            multi+=1
            u,supp,box = pair_data(w,active,t)
            boxes+=box
            a,b = raw(spec,cut)
            most = [max(a,most[0]),max(b,most[1])]
            if q>=3:
                triple+=1
                ratio3 = [max(a,ratio3[0]),max(b,ratio3[1])]
            if b>=lower:
                if q==2 and box and u in best and (
                        exact_box(t,supp,cut) or a==b==lower==upper):
                    assert a<=upper
                    equal+=1
                else:
                    # Distinguish unresolved arithmetic from a violation.
                    if a>upper:
                        raise ValueError(("upper bound violation",tag,t,cut,a,upper))
                    unresolved+=1
            if tag not in ADDED:
                continue
            l,h = factor(u)
            if l>upper:
                above+=1
            elif h>lower:
                assert u in best or l==h==lower==upper,(tag,u,h,best)
            if q==2:
                continue
            key = tuple(x for x,_ in active)
            if key not in stops:
                plain,scaled,number = tree(w,active,v0,rev)
                possible,val,z = feasible(scaled,v0,lower)
                uncertified+=1-possible
                paths+=number
                max_path=max(max_path,number)
                worst=max(worst,val/lower)
                stops[key]=plain,scaled
            # One finite tilt b=log(2), not the minimizing b. Use exact
            # cancellation of the product-law normalization throughout.
            plain,scaled=stops[key]
            num = sum(n<<s for s,n in spec if s>cut)
            den = sum(n for _,n in active)<<cut
            v = F(den,num)
            assert 0<v<=1
            value=F(e_total,den)
            assert value<=at(scaled if v>=v0 else plain,v)
            probe+=1
    if tag in prior:
        row=prior[tag]
        assert list(map(int,[row["assignments"],row["cuts"],row["boxes"]]))==[
            len(grid),cnt,boxes]
    if tag in ADDED:
        assert triple==probe
    assert equal>0 and most[0]<=upper and most[1]>=lower
    l,h=ppm(lower,upper)
    assert h-l<=2
    a,b=ppm(*ratio3)
    assert b-a<=2
    k = len(w)
    early = factor(restricted(w)) if k>=2 else (lower,upper)
    assert lower<=early[1]
    old = ppm(*early)
    assert old[1]-old[0]<=2
    return dict(grid=tag,sites=k,assignments=len(grid),cuts=cnt,
                multi=multi,three=triple,ties=equal,uncertain=unresolved,
                earlier_lo=old[0],earlier_hi=old[1],sharp_lo=l,sharp_hi=h,
                three_lo=a,three_hi=b,
                projection_above=above if tag in ADDED else "",
                tilt_checks=probe,distinct_events=len(stops),path_count=paths,
                most_paths=max_path,no_certificate=uncertified,
                worst_upper_ppm=ppm(worst,worst)[1] if stops else "")


def algebra():
    r=candidates(ADDED["R"])
    def val(x,v):
        return prod(1+v*t for t in x)/v
    assert r==((F(9),F(49)),(F(0),F(99)))
    v=F(41,441)
    assert val(r[0],F(1,21))==val(r[1],F(1))==100
    assert v>F(1,21) and val(r[0],v)==val(r[1],v)==F(4500,41)
    assert envelope(r)[:2]==(100,100)
    w=ADDED["T"]
    active=[(x,n) for x,n in base(w) if x[-1]==0 and 0 in x[:2]]
    t=((1,0),(1,0),(2,0))
    assert {x for x,n in active}=={x for x,n,s in weightspectrum(base(w),t) if s>2}
    u,_,_=pair_data(w,active,t)
    lo,hi=factor(u)
    print("Rare disjunction",u,ppm(lo,hi),"restricted",envelope(candidates(w))[:2])


def run(reverse=False,write=False,elapsed=0):
    assert elapsed>=0
    start = time.monotonic()
    path=HERE/"metrics"/"tiltcut_split_001.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==(
        "a9b2f3984671b312d9ba4a47a9e7180e71fc1c03d8e46bf5e26be16dc3b99745")
    rows = {r["grid"]:r for r in csv.DictReader(path.read_text("ascii").splitlines())}
    assert set(rows)==set(WEIGHTS)|set(NEW)|set(PLUS)
    algebra()
    regular = {j:tuple((1,)*m for m in v) for j,v in NEW.items()}
    plans = list({**ADDED,**WEIGHTS,**regular,**PLUS}.items())
    result=[]
    for tag,w in plans[::-1] if reverse else plans:
        row=fixed_numbers(tag,w,reverse,rows)
        result.append(row)
        duration=round(time.monotonic()-start,3)
        print(tag,*list(row.values())[2:],"elapsed",duration,flush=True)
        assert duration+elapsed<10800
    report("fork",result,("grid",),write)
    for g in (rows, ADDED):
        print({s:sum(int(r[s] or 0) for r in result if r["grid"] in g)
               for s in ("assignments","cuts","multi","three","ties","projection_above",
                         "tilt_checks","distinct_events","path_count","no_certificate","uncertain")})
    print("seconds",round(time.monotonic()-start,3))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--elapsed",type=float,default=0)
    a=parser.parse_args()
    run(a.reverse,a.write,a.elapsed)
