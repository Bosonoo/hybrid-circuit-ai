"""TILTPAIR. Projection probabilities and multiword cuts. Run with assertions."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product, combinations_with_replacement
from math import prod
from pathlib import Path
import argparse
import csv
import hashlib
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tiltcut import ppm,interval
from tiltmass import WEIGHTS,choices,base,weightspectrum,scores
from tiltcut_check import report

NEW=dict(I=(2,3),J=(2,3,4),K=(3,4,4),L=(2,)*5,M=(3,)*4,N=(2,)*7)


@lru_cache(maxsize=None)
def optimum(odds):
    """Enclose B(u) for nonnegative rational u, including zero."""
    assert len(odds) and all(u>=0 for u in odds)
    parts=[(u.numerator,u.denominator) for u in odds]
    if sum(F(a,a+b) for a,b in parts)<=1:
        value=prod(1+u for u in odds)
        return value,value
    q=1<<60

    def sign(n):
        factors=[b*q+n*a for a,b in parts]
        mul=prod(factors)
        return sum(n*a*(mul//f) for (a,b),f in zip(parts,factors,strict=True))-mul

    lo,hi=0,q
    while hi-lo>1:
        mid=(lo+hi)//2
        if sign(mid)>=0:
            hi=mid
        else:
            lo=mid
    assert lo>0 and sign(lo)<0<=sign(hi)
    if sign(hi)==0:
        lo=hi
    a,b=F(lo,q),F(hi,q)
    x=prod(1+a*u for u in odds)
    y=prod(1+b*u for u in odds)
    return x/b,min(x/a,y/b)


def restricted(w):
    r=sorted(F(min(a),sum(a)) for a in w)
    out=[1/u-1 for u in r]
    out[-1]=1/(2*r[-1])-1
    return tuple(sorted(out))


def pair_data(w,active,t):
    """Reference projection masses using integer site weights."""
    support=tuple({x[i] for x,n in active} for i in range(len(w)))
    rect=prod(map(len,support))==len(active)
    mass=sum(n for x,n in active)
    marked=tuple(row.index(max(row)) for row in t)
    assert marked in {x for x,n in active}
    v=[]
    deficit=F(0)
    for i,a in enumerate(w):
        # Summing active weights at the maximizing letter counts every
        # occupied fiber once because the score is additive.
        q=sum(n//a[j] for x,n in active if (j:=x[i])==marked[i])
        # Count the same projections without using the maximum.
        cells={x[:i]+x[i+1:]:n//a[x[i]] for x,n in active}
        assert q==sum(cells.values())
        if rect:
            assert q*sum(a[j] for j in support[i])==mass
        u=F(q*sum(a),mass)-1
        assert 0<=u<=F(sum(a),min(a))-1
        v.append(u)
        deficit+=1-F(min(a)*q,mass)
    assert deficit>=1-F(prod(min(site) for site in w),mass)
    return tuple(sorted(v)),support,rect


def exact_box(t,supp,cut):
    """Certify a rescaling of one common loss, without floating comparison."""
    losses=set()
    for a,b in zip(t,supp,strict=True):
        if any(a[j]!=max(a) for j in b):
            return False
        losses.update(max(a)-s for j,s in enumerate(a) if j not in b)
    return len(losses)==1 and sum(map(max,t))-cut==next(iter(losses))


@lru_cache(maxsize=32768)
def raw(spec,t):
    return interval(spec,t,48)


def certify(w,seq,t,level,spec,r2):
    rows=[(x,n) for x,n,s in seq if s>level]
    goods=len(rows)
    u,supp,box=pair_data(w,rows,t)
    lb,ub=raw(spec,level)
    L,U=optimum(u)
    # Equality at v=1 is rational. For a common score gap use the
    # indicator construction directly. Do not round up to a prediction.
    attained=lb==ub==L==U
    if box and exact_box(t,supp,level):
        assert lb<=U and ub>=L
        attained=True
    elif not attained:
        assert ub<L,("projection",w,t,level,u,lb,ub,L,U)
    tie=False
    if goods>=2 and len(w)>1:
        s0,s1=optimum(r2)
        if ub>=s0:
            assert goods==2 and box and attained,(w,t,level,goods)
            assert u==r2 or L==U==s0==s1,(w,t,level,u,r2)
            tie=True
        if goods>2:
            assert U<s0
    return goods,int(box),int(attained),int(tie),lb,ub


def evaluate(tag,w,rev,old):
    k=len(w)
    r2=restricted(w)
    a,b=optimum(r2)
    words=base(w)
    if rev:
        words.reverse()
    if tag in NEW:
        cases=[[(0,)+x for x in combinations_with_replacement(range(3),len(site)-1)]
               for site in w]
    else:
        cases=[choices(site) for site in w]
    settings=list(product(*cases))
    counts=Counter()
    boxes=attained=ties=multi=tri=allcuts=0
    best,best3=(F(0),F(0)),(F(0),F(0))
    for t in (settings[::-1] if rev else settings):
        seq=weightspectrum(words,t)
        spec=scores(seq)
        counts[spec]+=1
        for level,n in (spec[:-1][::-1] if rev else spec[:-1]):
            num,isbox,hit,tie,lower,upper=certify(w,seq,t,level,spec,r2)
            allcuts+=1
            boxes+=isbox
            attained+=hit
            ties+=tie
            if num>=2:
                multi+=1
                best=max(lower,best[0]),max(upper,best[1])
            if num>=3:
                tri+=1
                best3=max(lower,best3[0]),max(upper,best3[1])
    assert allcuts==sum((len(p)-1)*v for p,v in counts.items())
    assert 0<=ties<=multi<=allcuts
    out=dict(grid=tag,sites=k,words=len(words),assignments=len(settings),
             polynomials=len(counts),cuts=allcuts,
             distinct_cuts=sum(len(p)-1 for p in counts),
             rectangles=boxes,projection_hits=attained,multiple=multi,
             at_bound=ties,three=tri)
    for key,ends in (("bound",(a,b)),("multiple",best),("three",best3)):
        l,h=ppm(*ends)
        assert h-l<=2
        out[key+"_lo_ppm"]=l
        out[key+"_hi_ppm"]=h
    if tag in old:
        r=old[tag]
        for key in ("assignments","polynomials","cuts","distinct_cuts","multiple"):
            assert out[key]==int(r[key]),tag
        assert out["multiple_lo_ppm"]<=int(r["multiple_hi_ppm"])
        assert out["multiple_hi_ppm"]>=int(r["multiple_lo_ppm"])
        if k==1:
            # The one-site reference is exempt from the two-site theorem.
            out["bound_lo_ppm"]=out["bound_hi_ppm"]=-1
    else:
        assert len(settings)==prod(m*(m+1)//2 for m in NEW[tag])
        assert ties>0 and tri>0 and best3[1]<a
    return out


def run(rev=False,write=False):
    source=HERE/"metrics"/"tiltcut_mass_001.csv"
    digest="975c344b26b1e61b37304f54120cf2849631b55324f59bf6f718b636afd31dcb"
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
    old={a["grid"]:a for a in csv.DictReader(source.read_text("ascii").splitlines())}
    assert set(old)==set(WEIGHTS)
    fresh={j:tuple((1,)*n for n in v) for j,v in NEW.items()}
    inputs=list({**WEIGHTS,**fresh}.items())
    answers=[]
    start=time.monotonic()
    for tag,w in (inputs[::-1] if rev else inputs):
        data=evaluate(tag,w,rev,old)
        answers.append(data)
        print(tag,*[data[i] for i in ("cuts","rectangles","at_bound","three","three_hi_ppm")],
              flush=True)
        assert time.monotonic()-start<7200
    print("time",round(time.monotonic()-start,3),flush=True)
    report("pair",answers,("grid",),write)
    for t in (0,1):
        print(t,{i:sum(d[i] for d in answers if (d["grid"] in NEW)==t)
                 for i in ("assignments","cuts","distinct_cuts","rectangles",
                           "projection_hits","multiple","at_bound","three")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    a=p.parse_args()
    run(a.reverse,a.write)
