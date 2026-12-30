"""TILTSIZE. Rational checks of the assertions in TILTSIZE.md.

Integer weights use a common denominator and are not necessarily counts.
Per-list data include multiplicities from zero-loss sites. Logs are bounded
by intervals, and every reported tie has a separate exact check.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import comb, gcd, prod
from pathlib import Path
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tiltcut import interval
from tiltcut_check import report
from tiltedge import order, band
from tiltsum import log_bounds, SCALE


def beta(d):
    """Sharp multiplier at nonnegative integer dimension d."""
    assert 0 <= d == int(d)
    if d <= 2:
        return F(1 << d)
    return F(d**d, (d-1)**(d-1))


def ln(x):
    return log_bounds(x.numerator, x.denominator)


LL, LU = log_bounds(2, 1)


@lru_cache(maxsize=100000)
def target(p):
    """Lower and upper bounds for SCALE log B(log_2(1/p))."""
    assert 0 < p <= 1
    low, high = ln(1/p)
    if p >= F(1,4):
        return low, high
    # The function x log x - (x-1) log(x-1) increases for x>=2.
    d = F(low, LU)
    e = F(high, LL)
    assert 2 <= d <= e
    a = d*ln(d)[0] - (d-1)*ln(d-1)[1]
    b = e*ln(e)[1] - (e-1)*ln(e-1)[0]
    assert 0 < a <= b
    return a, b


def one_log(spec, cut, z, den, original, inside, closed):
    """At exp(b)=z/den check Z/W <= (1+p/W)^log2(1/p)."""
    high = spec[-1][0]
    low = spec[0][0]
    base = den**(high-cut)*z**(cut-low)
    # Each exponential weight is scaled by base, so a tie has weight base.
    w = sum(count*den**(high-score)*z**(score-low)
            for score,count in spec if score>cut or (closed and score==cut))
    allw = sum(count*den**(high-score)*z**(score-low) for score,count in spec)
    assert allw >= w >= inside*base > 0
    if original == inside:
        assert allw == w
        return "full"
    lo,hi = log_bounds(allw,w)
    a,b = log_bounds(original,inside)
    c,d = log_bounds(w+inside*base,w)
    if hi*LU < a*c:
        return "lt"
    if lo*LL > b*d:
        return "gt"
    j = original.bit_length()-inside.bit_length()
    if original == inside<<j and allw*w**(j-1) == (w+inside*base)**j:
        return "tie"
    return "open"


def direct(spec, cut, original, inside, tied, rev, counts):
    for z,den in order(((5,4),(2,1)),rev):
        for closed in order((0,1),rev):
            tag = one_log(spec,cut,z,den,original,inside+tied*closed,closed)
            counts["direct_"+tag] += 1


def binary(p):
    """Positive integer j if p is 2^(-j), or a negative marker."""
    if p.numerator == 1 and p.denominator & (p.denominator-1) == 0:
        return p.denominator.bit_length()-1
    return -1


def spectrum(items,rev=False):
    x = Counter({0:1})
    for loss,den in order(items,rev):
        q = Counter()
        for score,w in x.items():
            q[score] += (den-1)*w
            q[score-loss] += w
        x = q
    total = prod(v for _,v in items)
    assert sum(x.values()) == total and sum(v for v,_ in items) == -min(x)
    return tuple(sorted(x.items())), total


@lru_cache(maxsize=24000)
def optimized(spec,cut):
    g = gcd(*(s for s,_ in spec))
    assert g>0
    if g>1:
        return optimized(tuple((s//g,w) for s,w in spec),cut//g)
    return interval(spec,cut,52)


def optimized_kind(spec,cut,items,p,j,L,U):
    if p >= F(1,4):
        # Derivative at the unit tilt is the unnormalized centered mean.
        if sum((s-cut)*n for s,n in spec)>=0:
            assert L == U == 1/p
            return "endpoint"
        if U < 1/p:
            return "strict"
        return "contradiction" if L > 1/p else "undecided"
    left,right = target(p)
    if ln(U)[1] < left:
        return "strict"
    if ln(L)[0] > right:
        return "contradiction"
    # A power-of-two tie is checked against the entire loss profile.
    if (j>=3 and len(spec)==j+1 and cut<0 and
        all(w == spec[-1][1]*comb(j,i) and s == i*cut
            for i,(s,w) in enumerate(spec[::-1]))):
        assert all(den==2 for loss,den in items if loss) and L <= beta(j) <= U
        return "face"
    return "undecided"


def envelope(n,a,L,U,inverse,seen):
    assert 1<=L<=U
    z = seen[a]
    if L>z[0] or (L==z[0] and inverse<z[2]):
        z[2]=inverse
    z[0] = max(L,z[0])
    z[1] = max(U,z[1])
    assert 0<=a<=n


def drive(n,fair,rev):
    types = (tuple((j,2) for j in range(5)) if fair else
             tuple(product((1,2,3),(2,3,5))))
    decks = list(combinations_with_replacement(types,n))
    if fair:
        assert all(x[0]==0 for x in decks[0])
        decks = decks[1:]
    assert len(decks) == comb(n+len(types)-1,n)-int(fair)
    counts = Counter()
    seen = [[F(0),F(0),0] for _ in range(n+1)]
    envelope(n,0,F(1),F(1),1<<n,seen)
    for items in order(decks,rev):
        spec,N = spectrum(items,rev)
        for cut,tied in order(spec[:-1],rev):
            m = sum(w for s,w in spec if s>cut)
            p = F(m,N)
            j = binary(p)
            counts["cuts"] += 1
            counts["powers"] += int(j>0)
            counts["beyond"] += int(4*m<N)
            L,U = optimized(spec,cut)
            tag = optimized_kind(spec,cut,items,p,j,L,U)
            counts[tag] += 1
            if fair:
                # Smallest a with m >= 2^(n-a).
                a = n-(m.bit_length()-1)
                assert 1 <= a <= n and 1<<(n-a)<=m<1<<(n-a+1)
                envelope(n,a,L,U,m,seen)
            direct(spec,cut,N,m,tied,rev,counts)

    assert sum(counts[k] for k in ("endpoint","face","strict","undecided","contradiction")) == counts["cuts"]
    assert sum(counts[k] for k in ("direct_lt","direct_full","direct_tie","direct_open","direct_gt")) == 4*counts["cuts"]
    summary = dict(n=n,kind="fair" if fair else "mixed",lists=len(decks))
    for k in ("cuts","powers","beyond","endpoint","face","strict","undecided","contradiction",
              "direct_lt","direct_full","direct_tie","direct_open","direct_gt"):
        summary[k]=counts[k]
    rows = []
    if fair:
        for r,(l,u,m) in enumerate(seen):
            assert l<=beta(r)<=u and m>=1<<(n-r)
            if r:
                assert seen[r-1][1]<l
            # Concrete evidence of sharpness in every tier.
            spec0 = tuple((s,comb(r,-s)<<(n-r)) for s in range(-r,1))
            if r:
                lo,hi = optimized(spec0,-1)
                assert lo<=beta(r)<=hi
            row = dict(n=n,restriction=r,minimum=1<<(n-r),size=m,
                       numerator=beta(r).numerator,denominator=beta(r).denominator)
            band(row,"grid",l,u)
            rows.append(row)
    return summary,rows

def diff(c,v):
    """Outward bounds for (log 2)*J(c,v), in units 10^(-40)."""
    a,b = ln(1+c)
    x,y = ln(1+v)
    r,s = ln(1+c*v)
    return a*x-LU*s, b*y-LL*r


def splits(r,rev):
    low = []
    counts = Counter()
    for j in order(range(1,24),rev):
        p = r*j/24
        c = (r-p)/(1-r)
        for i in order(range(1,32),rev):
            v = F(i,32)
            a,b = diff(c,v)
            for t in order(range(17),rev):
                s = v*p + r*(1-v)*t/16
                assert v*p<=s<=r-(r-p)*v
                A,B = diff(c/p,v*p/s)
                L,H = a-s*B, b-s*A
                assert L<=H
                counts["cases"] += 1
                counts["strict" if L>0 else ("wrong" if H<0 else "open")] += 1
                counts["small"] += int(c<p)
                low.append((L,H,j,i,t))
    a,b,j,i,t = min(low,key=lambda q:(q[0],q[2:]))
    assert counts["cases"]==23*31*17
    # L / (SCALE * upper bound of SCALE log(2)) is a lower bound on slack.
    row = dict(eighths=int(8*r),cases=counts["cases"],small=counts["small"],
               strict=counts["strict"],wrong=counts["wrong"],unresolved=counts["open"],
               j=j,i=i,t=t)
    row["min_trillion"] = int(a*10**12//(SCALE*LU))
    row["min_hi_trillion"] = int(-(-min(z[1] for z in low)*10**12//(SCALE*LL)))
    return row


def depth(j):
    """Use j active bits and 1000-j neutral bits."""
    a = beta(j)
    b = beta(1000)
    row = dict(j=j,ambient=1000)
    band(row,"factor",a,a)
    band(row,"allbits",b,b)
    if j==2:
        band(row,"cost",F(0),F(0))
    else:
        x,y = ln(a)
        low,hi = F(j*LL-y,SCALE),F(j*LU-x,SCALE)
        assert 0<low<=hi
        band(row,"cost",low,hi)
        band(row,"factor_per_nat",a/hi,a/low)
    if j==2:
        row["factor_per_nat_lo"]=row["factor_per_nat_hi"]=""
    return row


def exception():
    """A required violation outside the hypotheses."""
    spec=((-2,225),(-1,30),(0,1))
    a,b=interval(spec,-1,52)
    assert a<=60<=b and a>21>beta(8)
    assert one_log(spec,-1,15,1,256,1,0)=="gt"
    row=dict(sites=2,denominator=16,inverse_mass=256,d=8,tilt=15)
    band(row,"actual",a,b)
    band(row,"comparison",beta(8),beta(8))
    return row


def main(rev,write):
    start=time.monotonic()
    def elapsed():
        s=time.monotonic()-start
        assert s<14400
        return round(s,3)

    def score():
        summary=[]
        checks=[]
        for fair in order((True,False),rev):
            for n in order(range(2,13 if fair else 7),rev):
                row,ev=drive(n,fair,rev)
                summary.append(row)
                checks.extend(ev)
                print(row,elapsed(),flush=True)
        report("sizes",summary,("kind","n"),write)
        report("size_faces",checks,("n","restriction"),write)
        for label in ("fair","mixed"):
            group = [r for r in summary if r["kind"]==label]
            print(label,{k:sum(r[k] for r in group) for k in summary[0] if k not in ("kind","n")})
        bad = ("undecided","contradiction","direct_open","direct_gt")
        assert all(all(r[k]==0 for k in bad) for r in summary)

    def split():
        rows = [splits(F(i,8),rev) for i in order(range(1,5),rev)]
        report("size_split",rows,("eighths",),write)
        assert all(r["strict"]==r["cases"] for r in rows)
        print("Split comparison",sum(r["cases"] for r in rows),elapsed(),flush=True)

    def depthcurve():
        points = [depth(j) for j in order((2,3,4,6,8,12,20,50,100,1000),rev)]
        report("size_cost",points,("j",),write)
        report("size_exception",[exception()],("sites",),write)
        print("Transform and negative control",elapsed(),flush=True)
    for f in order((depthcurve,split,score),rev):
        f()
    print("seconds",elapsed())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    main(args.reverse,args.write)
