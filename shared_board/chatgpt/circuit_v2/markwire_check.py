"""MARKWIRE. Rebuild exact combinatorial and rectified computations."""
import argparse
from fractions import Fraction as F
import itertools as it
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from smoothwire import roster
import markwire_cases as cases
import markwire as m

START=time.monotonic()


def integer_local(w,k):
    # Unscaled symbolic calculation used to cover a large number of cases.
    # The actual continuous protocol is independently implemented in markwire.
    sums=[0]
    for t in range(1,k+1):
        a,b=[p%(1<<t) for p in w if p>>t&1]
        sums.append(m.code(a,t)+m.code(b,t))
    result=[]
    for member in w:
        v=m.code(member,k+1)
        for j in range(k,0,-1):
            mark,u=m.prior(v,j)
            v=sums[j]-u if mark else u
            assert 0<=v<=1<<(j-1)
        result.append(v)
    return tuple(result)


def scale_test(w,k,dimension,kind,salt):
    def error(j,g):
        return (1,-1,1-2*((j+g)%2),F(((j+1)*7+5*g)%13-6,6))[salt]
    X,signal,rho=m.listen(w,k,dimension,kind,error)
    bits=cases.forward(w,k)
    results=0
    for j in range(1,k+1):
        for word,b in zip(w,bits[j],strict=True):
            p=word%(1<<(j+1))
            want=(2*b-1)*X
            if dimension==1:
                got=m.from_sums(p,j,[row[0] for row in signal[:j]],X,rho[:j])
                assert got==want
                results+=1
            if j<=4:
                got=m.from_vectors(p,j,signal[:j],X,rho[:j])
                assert got==want
                results+=1
    return results


def endpoint_cases(t):
    # At known scale the last-use packing radius is tight for our code.
    # Consecutive symbols induce touching receipts and opposite local signs.
    N=1<<(t-1)
    for u in range(N):
        init,prior=cases.competing(t,u,u+1)
        centers=[]
        for a in (0,1):
            w,truth=cases.build(7,init,prior+[(2,a)])
            emits=[m.codewords(v,t,1) for v in w]
            y=sum(F(z[0],N*7) for z in emits if z is not None)
            centers.append((y,int(truth[-1]==2)))
        assert centers[1][0]-centers[0][0]==2*m.safe(t,1,"exact")/7
        assert centers[1][1]!=centers[0][1]
    return N


def check_digits(t):
    N=1<<(t-1)
    visits=0
    for a in (0,1):
        x=F(1,6) if a==0 else F(1,10**18+3)
        rho=F(499,1000)
        for s in range(N+1):
            for h in (-1,1):
                bits=m.greedy((s+h*rho)*x,x,rho,t)
                assert all(b in (0,x) for b in bits)
                assert m.dot(bits)==s*x
                visits+=1
    return visits


def run(reverse,write):
    def count(k):return sorted(range(1,k+1),reverse=reverse)
    def flip(seq):return seq[::-1] if reverse else seq
    def save(n,items):
        keys=lambda t:(t["t"],t.get("m",0),t.get("scale",""))
        table("mark_"+n,sorted(items,key=keys),write)
    def budget():
        if time.monotonic()-START>=1800:raise RuntimeError("30 minute audit limit")
    exact=[]
    prefix=[]
    lower=[]
    levels=[]
    for t in count(12):
        budget()
        N=1<<(t-1)
        for d in count(10):
            L=m.width(t,d)
            assert L**d<N+1<=(L+1)**d
            levels.append(dict(t=t,m=d,clique=N+1,L=L,exact_den=2*L,
                               noisy_zero_den=6*L+1,noisy_half_den=4*L+1,
                               varying_upper_den=L))
        tests=0
        if t<=9:
            pairs=tuple(it.combinations(range(N+1),2))
            for a,b in flip(pairs):
                cases.example(t,a,b)
                tests+=1
            assert tests==math.comb(N+1,2)
        lower.append(dict(t=t,allpairs=tests,adjacent=endpoint_cases(t),digit=check_digits(t)))
        if t<=6:
            worlds=roster(t)
            checked=0
            for index,p in enumerate(flip(worlds)):
                if index%500==0:budget()
                w=p+(0,)
                assert cases.forward(w,t)[-1]==integer_local(w,t)
                checked+=len(w)
            exact.append(dict(t=t,worlds=len(worlds),sites=checked))
        # All histograms through three events, four structured tests later.
        selected=[w+(0,) for w in roster(t)] if t<=3 else list(cases.paired(t))
        for d in count(3 if t<=4 else 1):
            for mode in flip(["exact","zero","half"]):
                calls=0
                for w in flip(selected):
                    for salt in flip(range(4)):
                        calls+=scale_test(w,t,d,mode,salt)
                prefix.append(dict(t=t,m=d,scale=mode,histories=len(selected),errors=4,scores=calls))
        print(t,tests,len(selected),round(time.monotonic()-START,3),flush=True)
    budget()
    save("base",exact)
    save("prefix",prefix)
    save("pairs",lower)
    save("levels",levels)
    print("histories",sum(v["worlds"] for v in exact),"sites",sum(v["sites"] for v in exact))
    print("continuous",sum(v["scores"] for v in prefix))
    print("pairs",sum(v["allpairs"] for v in lower),"boundaries",sum(v["adjacent"] for v in lower),
          "digit points",sum(v["digit"] for v in lower))
    budget()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    cfg=p.parse_args()
    run(cfg.reverse,cfg.write)
