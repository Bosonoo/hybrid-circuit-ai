"""SMOOTHWIRE. Exact history counts, alternating inputs and sharp polynomial scores.

No fitted weights. The reference assignment is used solely for scoring.
All binary selections below act on local input bits or the public clock.
"""
import argparse
from collections import Counter
from fractions import Fraction
import itertools as it
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairwire import table


def roster(k):
    """Unordered nonempty words after k exchanges, low bit for opening."""
    assert k >= 0
    seen = {(1,)}
    for j in range(1, k+1):
        fresh = set()
        for w in seen:
            n = len(w)
            for a in range(n+1):
                for b in range(a+1, n+1+int(a==n)):
                    record = list(w+(0,0))
                    record[a] |= 1 << j
                    record[b] |= 1 << j
                    fresh.add(tuple(sorted(v for v in record if v)))
        seen = fresh
    return sorted(seen)


def marks(w, j):
    a,b = (i for i,v in enumerate(w) if v >> j & 1)
    return a,b


def holder(w, k):
    y, = (i for i,v in enumerate(w) if v & 1)
    for j in range(1, k+1):
        a,b = marks(w,j)
        if y == a:
            y = b
        elif y == b:
            y = a
    return y


def layers(r, kind, bs):
    """Alternating family. Return opening site and chronological real pairs."""
    assert r >= 1 and len(bs) == r and set(bs) <= {0,1}
    pairs=[]
    for j in range(r):
        flip = bs[j] if j else 0
        for i in (0,1):
            pairs.append((2*j+(i ^ flip), 2*j+2+i))
    if kind == "short":
        pairs.pop()
    elif kind == "long":
        pairs.append((2*r+2,2*r+3))
    else:
        assert kind == "even"
    return bs[0], tuple(pairs)


def local(r, kind, bs):
    owner, pairs = layers(r,kind,bs)
    raw = [0]*(2*r + (4 if kind=="long" else 2))
    raw[owner] = 1
    for j,(a,b) in enumerate(pairs,1):
        raw[a] |= 1 << j
        raw[b] |= 1 << j
    return tuple(raw)


def alternating(r, kind, reverse):
    k = 2*r + {"short":-1,"even":0,"long":1}[kind]
    sites = 2*r+(4 if kind=="long" else 2)
    fixed = tuple(1 << j for j in range(2*r-1,min(k,2*r)+1))
    base = local(r, kind, (0,)*r)
    single = [local(r,kind,tuple(int(j==i) for j in range(r))) for i in range(r)]
    # Each site changes its record with at most one coordinate.
    depends = [tuple(j for j in range(r) if base[i]!=single[j][i])
               for i in range(sites)]
    assert all(len(v)<=1 for v in depends)
    signed = Counter()
    hist = set()
    words = 0
    for u in (reversed(range(1<<r)) if reverse else range(1<<r)):
        bits = tuple(u >> i & 1 for i in range(r))
        w = local(r, kind, bits)
        assert len(w)==sites and w[2*r:2*r+len(fixed)]==fixed
        for i,d in enumerate(depends):
            assert w[i] == (single[d[0]][i] if d and bits[d[0]] else base[i])
            words += 1
        odd = sum(bits)%2
        winner = holder(w,k)
        if kind=="short":
            assert (winner == 2*r) == (not odd)
        else:
            assert winner == 2*r+odd
        hist.add(tuple(sorted(w)))
        signed[odd] += 1
    assert len(hist)==1<<r and signed[0]==signed[1]==1<<(r-1)
    # A multilinear monomial of smaller degree omits at least one bit.
    # Test every such support by the counts of odd and even extensions.
    zero = 0
    for support in range((1<<r)-1):
        degree=support.bit_count()
        even=odd=0
        for number in range(r-degree+1):
            count=math.comb(r-degree,number)
            if (degree+number)%2: odd+=count
            else: even+=count
        assert even==odd
        zero+=1
    return dict(r=r,kind=kind,steps=k,sites=sites,worlds=len(hist),each=signed[0],
                varying=sum(map(len,depends)),words=words,zero=zero)


def signed(w):
    return tuple(1 if v & 1 else -1 for v in w)


def score(w,k):
    """Integer common scales, x=1/n. Start a block with a=(x**r/D)*c.
    After 2r+1 swaps use x**(r+1)/D for signs, x**r/(2*D**2) for ranks.
    After 2r swaps use x**r/D for both.
    """
    c = signed(w)
    D = 1
    for j in range(1,k+1,2):
        A = tuple((v>>j)&1 for v in w)
        E = sum(q for q,f in zip(c,A) if f)
        first = tuple(E-q if f else q for q,f in zip(c,A))
        if j==k:
            out = tuple(-q if f else 2*D*q for q,f in zip(c,A))
            return first,D,out,2*D*D
        B = tuple((v>>(j+1))&1 for v in w)
        Z = sum((4*D if g else 1)*q for q,f,g in zip(c,A,B) if f!=g)
        c = tuple(Z+(q if f else -4*D*q) if g else 8*D*b
                  for q,f,g,b in zip(c,A,B,first))
        D = 8*D**2
    return c,D,c,D


def gap(results, winner):
    vals,sd,scores,rd = results
    high = min((q if i==winner else -q) for i,q in enumerate(vals))
    dist = scores[winner]-max(q for i,q in enumerate(scores) if i!=winner)
    assert 0<high<=sd and 0<dist<=2*rd
    assert all(abs(q)<=sd for q in vals) and all(abs(q)<=rd for q in scores)
    return high,dist


def enumerate_scores(k,reverse):
    worlds=roster(k)
    margins={}
    falling=Counter()
    for h in (reversed(worlds) if reverse else worlds):
        # One spare copy represents all inactive sites if any.
        w=h+(0,)
        i=holder(w,k)
        value=score(w,k)
        a,b=gap(value,i)
        if len(h)>1:
            assert gap(score(h,k),i)==gap(tuple(x[:-1] if isinstance(x,tuple) else x
                                                for x in value),i)
        counts=Counter(h)
        assert counts[h[i]]==1
        falling[len(h)] += math.factorial(len(h))//math.prod(
            math.factorial(n) for n in counts.values())
        key=len(h)
        if key not in margins:
            margins[key]=[0,a,b]
        z=margins[key]
        z[0]+=1
        z[1]=min(z[1],a)
        z[2]=min(z[2],b)
    for n in range(2,2*k+4):
        total=sum(math.comb(n,m)*a for m,a in falling.items())
        assert total == n*math.comb(n,2)**k
    n=2*k+2
    a=min(v[1] for v in margins.values())
    b=min(v[2] for v in margins.values())
    return dict(k=k,types=len(worlds),records=sum(map(len,worlds)),
                n=n,placements=n*math.comb(n,2)**k,
                sign_power=(k+1)//2,rank_power=k//2,
                sign_min=a,sign_scale=value[1],
                rank_min=b,rank_scale=value[3]),[
        dict(k=k,active=m,types=v[0],all_active_orders=falling[m],
             with_spare_sign=v[1],with_spare_rank=v[2])
        for m,v in sorted(margins.items())]

def signed_mean(numbers):
    # A transmission in [0,1] followed by affine local decoding.
    assert min(numbers)>=-1 and max(numbers)<=1
    received=sum((1+v)/2 for v in numbers)/len(numbers)
    return 2*received-1


def literal(w,k):
    """Direct broadcast implementation returning both outputs in rational units."""
    n=len(w)
    x=Fraction(sum(b&1 for b in w),n)
    a=list(map(Fraction,signed(w)))
    p=Fraction(1)
    for j in range(1,k+1,2):
        A=[int(v>>j&1) for v in w]
        E=signed_mean([s*t for s,t in zip(a,A)])
        first=[E-x*u if lit else x*u for u,lit in zip(a,A)]
        if k==j:
            rank=[-p*u/2 if lit else u for u,lit in zip(a,A)]
            return first,rank
        B=[int(v>>(j+1)&1) for v in w]
        Z=signed_mean([s*(b*(1-f)+p*f*(1-b)/4) for s,f,b in zip(a,A,B)])
        a=[(Z-(1-f)*x*s+p*f*x*s/4)/2 if lit else y
           for s,f,lit,y in zip(a,A,B,first)]
        p=p*p/8
    return a,a


def rectified(w,k):
    """Local signs with magnitude x, using T(T+1)/2 additional scalar means."""
    n=len(w)
    x=Fraction(sum(v&1 for v in w),n)
    z=[x*(v&1) for v in w]
    touched=[]
    means=0
    for t in range(1,k+1):
        # Contacts are bits. Products in the next two lines are Boolean selection.
        def now(v):
            return (v>>t)&1
        def send(j):
            return signed_mean([Fraction(now(v)*(v>>j&1)*
                (-1)**sum(v>>i&1 for i in range(j+1,t))) for v in w])
        new=send(0)
        for j in range(1,t):
            weight=send(j)
            assert -2*x<=weight<=2*x
            threshold=2*touched[j-1]
            new+=max(-threshold,min(weight,threshold))
        means+=t
        assert new in (0,x)
        touched.append(new)
        z=[new-u if now(v) else u for u,v in zip(z,w)]
        assert sum(z)==x and set(z)=={0,x}
    assert means==math.comb(k+1,2)
    return tuple(2*t-x for t in z)


def compare(w,k):
    s,d,r,c=score(w,k)
    a,b=literal(w,k)
    scale=len(w)**(k//2)
    assert [Fraction(i,d*scale*len(w)**(k%2)) for i in s]==a
    assert [Fraction(i,c*scale) for i in r]==b
    v=rectified(w,k)
    goal=holder(w,k)
    assert v[goal]==Fraction(1,len(w))
    assert min(v)==-v[goal] and all(bool(q>0)==(i==goal) for i,q in enumerate(a))
    assert b[goal]>max(q for i,q in enumerate(b) if i!=goal)


def literal_test(k,reverse):
    if k<=4:
        words=roster(k)
    else:
        code="long" if k%2 else "even"
        r=k//2
        words=[local(r,code,v) for v in it.product((0,1),repeat=r)]
    calls=0
    for w in (reversed(words) if reverse else words):
        for extra in (0,1,7):
            compare(w+(0,)*extra,k)
            calls+=1
    return dict(k=k,deck="all" if k<=4 else "lanes",types=len(words),
                tests=calls,realizations=2*calls,per_linear=math.comb(k+1,2)+1,
                per_polynomial=k+1)


def all_checks(reverse,write):
    def series(n):return list(range(1,n+1))[::(-1 if reverse else 1)]
    first=[]; second=[]
    for k in series(6):
        row,sub=enumerate_scores(k,reverse)
        first.append(row)
        second+=sub
        print(row,flush=True)
    table("smooth_scale",sorted(first,key=lambda r:r["k"]),write)
    table("smooth_coverage",sorted(second,key=lambda r:(r["k"],r["active"])),write)
    direct=[literal_test(k,reverse) for k in series(10)]
    table("smooth_direct",sorted(direct,key=lambda r:r["k"]),write)
    parities=[alternating(r,t,reverse) for r in series(12) for t in ("short","even","long")]
    table("smooth_lanes",sorted(parities,key=lambda v:(v["r"],v["steps"])),write)
    print("Direct",sum(r["tests"] for r in direct),"alternating",
          sum(r["worlds"] for r in parities), "monomials",sum(r["zero"] for r in parities))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    start=time.monotonic()
    all_checks(a.reverse,a.write)
    print(round(time.monotonic()-start,3))
