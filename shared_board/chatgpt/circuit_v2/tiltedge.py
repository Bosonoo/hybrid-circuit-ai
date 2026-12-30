"""TILTEDGE. Closed intervals by exact arithmetic on samples without replacement.

See TILTEDGE.md. No random state, downloads or model files.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import shake_256
from itertools import combinations, combinations_with_replacement
from math import prod, isqrt, comb
from pathlib import Path
import argparse
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tiltcut import interval, ppm, shell
from tiltcut_check import report


def order(xs,reverse):
    return reversed(xs) if reverse else iter(xs)


def root(q,bits=78):
    """Enclose a nonnegative square root on a binary grid."""
    assert q>=0
    d=1<<bits
    a=isqrt(int(q*d*d))
    z=F(a,d)
    assert z*z<=q<(z+F(1,d))**2
    return z,z if z*z==q else z+F(1,d)


def constants(n):
    assert n>=4
    l,h=n-2,n-3
    two=tuple(l+a for a in root(F(comb(l,2))))
    tri=((F(comb(n,2),3),)*2 if h<=3 else
         tuple(h+2*a for a in root(F(comb(h,2),3))))
    assert (two[0]>tri[1] if n<=19 else two[1]<tri[0])
    return tuple(2*v for v in two),two,tri


@lru_cache(maxsize=16000)
def exact(spec,cut):
    return interval(spec,cut,50)


def band(row,prefix,a,b):
    lo,hi=ppm(a,b)
    assert hi-lo<=2 and 0<=lo
    row[prefix+"_lo"]=lo
    row[prefix+"_hi"]=hi


def edge_scan(n,rev):
    group=constants(n)
    upper=[F(0)]*3
    lower=upper.copy()
    count=[0]*3
    equal=[0]*3
    open_cases=[0]*3
    edges=list(order(list(combinations(range(n),2)),rev))
    trials=list(combinations_with_replacement(range(4),n-1))[1:]
    assert len(trials)==comb(n+2,3)-1
    for xs in order(trials,rev):
        x=(0,)+xs
        spec=tuple(sorted(Counter(x[i]+x[j] for i,j in edges).items()))
        for cut,_ in order(spec[:-1],rev):
            m=sum(z for s,z in spec if s>cut)
            idx=min(m,3)-1
            lo,hi=exact(spec,cut)
            count[idx]+=1
            lower[idx]=max(lo,lower[idx])
            upper[idx]=max(hi,upper[idx])
            L,U=group[idx]
            if lo>U:
                raise AssertionError((n,x,spec,cut,m,lo,U))
            if hi<L:
                continue
            # Endpoint identity, or a uniform gap construction with
            # exactly the two specified vertex levels and the right counts.
            if lo==hi==L==U:
                equal[idx]+=1
            elif (m in (1,3) and len(set(x))==2 and
                  x.count(x[-1])==(2 if m==1 else 3) and cut==x[-1]):
                equal[idx]+=1
            else:
                open_cases[idx]+=1
    assert equal[0]>0 and equal[2]>0
    rows=[]
    for j in range(3):
        r=dict(n=n,minimum=j+1,trials=len(trials),cuts=count[j],
               attained=equal[j],unresolved=open_cases[j])
        band(r,"predicted",*group[j])
        band(r,"observed",lower[j],upper[j])
        rows.append(r)
    return rows


def sequence(n,denom,rev):
    x=(denom+1,denom,1)+(0,)*(n-3)
    spec=tuple(sorted(Counter(a+b for a,b in
                       combinations(list(order(x,rev)),2)).items()))
    cut=denom+1
    assert sum(q for a,q in spec if a>cut)==2
    lo,hi=exact(spec,cut)
    L,U=constants(n)[1]
    assert hi<=L or lo==hi==L==U
    r=dict(n=n,denominator=denom)
    band(r,"ratio",lo,hi)
    band(r,"share",lo/U,hi/L)
    return r


def analytic(k,l):
    """Minimize the new upper estimate by its quadratic sign."""
    def sign(x):
        return (k-1)*comb(l,2)*x*x+(k-2)*l*x-1
    a,b=F(0),F(1)
    if sign(b)==0:
        a=b
    else:
        for _ in range(88):
            x=(a+b)/2
            if sign(x)>=0:
                b=x
            else:
                a=x
    assert 0<a<=b<=1 and sign(a)<=0<=sign(b)
    def val(t):
        return (1+2*l*t+comb(l,2)*t*t)**k
    return root(val(a)/b**2)[0],root(val(b)/a**2)[1]


def comparisons(k,l):
    lo,hi=interval(shell("slice",k+l,k),-1,68)
    a,b=analytic(k,l)
    c,d=analytic(l,k)
    old=k*l*min(F(k,k-1)**(k-1),F(l,l-1)**(l-1))
    assert min(b,d)<old
    if k==2:
        assert lo<=b and hi>=a and a<=constants(k+l)[0][1] and c<=d
        if l>2:
            assert b<c
    else:
        assert hi<min(a,c)
    if k<l:
        assert b<c or d<a
    out=dict(rank=k,other=l)
    for tag,L,U in (("vertex",lo,hi),("two",a,b),("dual",c,d),("old",old,old)):
        band(out,tag,L,U)
    return out


@lru_cache(maxsize=20)
def setup(k,l):
    vertices=[sum(1<<j for j in x) for x in combinations(range(k+l),k)]
    ix={v:i for i,v in enumerate(vertices)}
    edges=[]
    for v in vertices:
        link=sum(1<<ix[v^(1<<i)^(1<<j)] for i in range(k+l) if v>>i&1
                 for j in range(k+l) if not v>>j&1)
        assert link.bit_count()==k*l
        edges.append(link)
    return vertices,edges


def signs(k,l,w,all_hits,boundary):
    """All scores here are integer masses. Square the proposed inequality."""
    a=boundary
    b=k*l*w
    left=all_hits**2*b**(2*k)
    right=w**2*(b*b+2*l*a*b+comb(l,2)*a*a)**k
    assert left<=right
    # Descriptive diagnostic only. Try replacing the two-site estimate
    # with the whole singleton polynomial. No proof in higher rank.
    m=min(k,l)
    shell_poly=sum(comb(k,j)*comb(l,j)*a**j*b**(m-j) for j in range(m+1))
    return int(left==right),int(w*shell_poly<all_hits*b**m)


def draws(k,l,L,rev):
    for i in order(range(128),rev):
        note=f"TILTEDGE/{k}/{l}/{i}".encode("ascii")
        raw=shake_256(note).digest((L+7)//8)
        yield "generated",int.from_bytes(raw,"little")&((1<<L)-1) or 1
    for i in order(range(L),rev):
        yield "singleton",1<<i
    yield "full",(1<<L)-1


def mass(weight,t):
    return prod(n for j,n in enumerate(weight) if t>>j&1)


def layer(k,l,rev,full=False):
    n=k+l
    vertices,edges=setup(k,l)
    L=len(vertices)
    patterns=[("ones",(1,)*n),("steps",tuple(range(1,n+1))),
              ("powers",tuple(1<<j for j in range(n)))]
    # Complementation with reciprocal weights. The complement index list
    # is in reverse lexicographic order. Recreate every adjacency mask.
    dv,de=setup(l,k)
    pairs=list(zip(vertices,dv[::-1],strict=True))
    assert all(a^b==(1<<n)-1 for a,b in pairs)
    def mirror(mask):
        return int(format(mask,f"0{L}b")[::-1],2)
    assert list(map(mirror,edges))==de[::-1]
    out=[]
    for tag,weights in order(patterns,rev):
        array=[mass(weights,v) for v in vertices]
        scale=prod(weights)
        other=[scale//v for v in weights]
        assert [mass(other,v) for v in reversed(dv)]==[v*scale**(l-1) for v in array]
        total=sum(array)
        tested=tied=dual_tied=more_miss=0
        tally=Counter()
        if full:
            assert k==2 and n<=6
            samples=(("all",c) for c in order(range(1,1<<L),rev))
        else:
            samples=draws(k,l,L,rev)
        for typ,bit in samples:
            inside=exit_sum=0
            for i in order(range(L),rev):
                if bit>>i&1:
                    inside+=array[i]
                else:
                    exit_sum+=array[i]*(bit&edges[i]).bit_count()
            assert 0<inside<=total
            a,x=signs(k,l,inside,total,exit_sum)
            b,y=signs(l,k,inside,total,exit_sum)
            assert x==y
            tally[typ]+=1
            tested+=1
            tied+=a
            dual_tied+=b
            more_miss+=x
        assert tested==((1<<L)-1 if full else 129+L)
        out.append(dict(rank=k,other=l,law=tag,group="every" if full else "subset",
                        trials=tested,ties=tied,dual_ties=dual_tied,extension_fail=more_miss))
    return out


def run(rev=False,write=False,elapsed=0):
    assert elapsed>=0
    start=time.monotonic()
    def stamp():
        t=round(time.monotonic()-start,3)
        assert t+elapsed<7200
        return t
    def panels():
        scans=[]
        steps=[]
        for n in order(range(4,25),rev):
            rows=edge_scan(n,rev)
            steps.extend(sequence(n,m,rev) for m in order((4,16,64),rev))
            scans.extend(rows)
            print(n,[w["cuts"] for w in rows],[w["unresolved"] for w in rows],stamp(),flush=True)
        report("edges",scans,("n","minimum"),write)
        report("steps",steps,("n","denominator"),write)
        for j in (1,2,3):
            print(j,{key:sum(q[key] for q in scans if q["minimum"]==j)
                     for key in ("trials","cuts","attained","unresolved")})
    def linked():
        data=[]
        for n in order(range(4,7),rev):
            data.extend(layer(2,n-2,rev,True))
        for k in order(range(2,7),rev):
            for l in order(range(2,7),rev):
                data.extend(layer(k,l,rev))
            print("fixed",k,len(data),stamp(),flush=True)
        for g in ("every","subset"):
            print(g,{key:sum(q[key] for q in data if q["group"]==g)
                     for key in ("trials","ties","dual_ties","extension_fail")})
        report("links",data,("group","rank","other","law"),write)
    def analytic_rows():
        vals=[comparisons(k,j*k) for k in order((2,3,4,8,16,32,64),rev) for j in order((1,2),rev)]
        report("link_bounds",vals,("rank","other"),write)
    for fn in order((analytic_rows,panels,linked),rev):
        fn()
    print("seconds",stamp())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--elapsed",type=float,default=0)
    a=parser.parse_args()
    run(a.reverse,a.write,a.elapsed)
