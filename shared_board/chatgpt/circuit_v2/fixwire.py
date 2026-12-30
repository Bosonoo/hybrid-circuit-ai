"""FIXWIRE. Count all local records for one, two or three real swaps.

A distinguished site starts with the token. Its incidence column a and
the unordered multiset b of nonempty incidences outside it are sufficient.
Bits have the earliest event at weight 1. Contents are exchanged only in
the examiner which builds the labels.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, combinations_with_replacement
from math import factorial, prod, comb
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table


def falling(n,r):
    assert n>=0 and r>=0
    return prod(n-i for i in range(r))


@dataclass(frozen=True)
class Column:
    a:int
    b:tuple
    truth:tuple
    w:int


def compute(t,a,b):
    p=0
    goals=[]
    for j in range(t):
        x,y=(h for h,c in enumerate((a,)+b) if (c>>j)&1)
        if p==x:p=y
        elif p==y:p=x
        goals.append(0 if p==0 else b[p-1]% (2**(j+1)))
    den=prod(factorial(r) for r in Counter(b).values())
    assert (1<<t)%den==0
    return Column(a,b,tuple(goals),(1<<t)//den)


@lru_cache(None)
def paths(t):
    assert t in (1,2,3)
    rows=[]
    for k in range(1,2*t+1):
        for b in combinations_with_replacement(range(1,1<<t),k):
            x=[sum((v>>i)&1 for v in b) for i in range(t)]
            if any(m<1 or m>2 for m in x):continue
            a=sum((2-v)<<i for i,v in enumerate(x))
            rows.append(compute(t,a,b))
    assert len(rows)==(2,9,66)[t-1]
    return tuple(sorted(rows,key=lambda z:(z.a,z.b)))


def weight(rows,n):
    return sum(falling(n-1,len(q.b))*q.w for q in rows)


def omit(row,t):
    mask=(1<<t)-1
    return row.a&mask,tuple(sorted(h&mask for h in row.b if h&mask))


def rank(order):
    return (0,)+tuple(order.index(i)+1 for i in range(1,len(order)+1))


def goal(row,scores):
    """Nonopening maximum h. A return needs cutoff >= h and a new
    holder needs cutoff < h plus a unique leading record of its type.
    """
    h=max(scores[j] for j in row.b)
    g=row.truth[-1]
    if not g:return h,1
    return (h,-1) if scores[g]==h and row.b.count(g)==1 else (0,0)


def correct(code,cut):
    h,sign=code
    return bool(sign and (cut>=h)==(sign>0))


def extend(active):
    short=paths(2)
    at={(v.a,v.b):i for i,v in enumerate(short)}
    return tuple(active[at[omit(v,2)]] for v in paths(3))


def collected(rows,mask):
    vals=[0]*(2*len(rows[0].truth)+1)
    for row,ok in zip(rows,mask,strict=True):
        if ok:vals[len(row.b)]+=row.w
    return tuple(vals)


def slug(xs):
    return "".join(map(str,xs))


def candidates():
    rows=paths(2)
    for order in permutations((1,2,3)):
        r=rank(order)
        for e in range(4):
            cuts=(3,0,0,e)
            picks=tuple(int(correct(goal(x,r),cuts[x.a])) for x in rows)
            yield slug(order)+str(e),picks


def prefix():
    # Keep one representative of each inclusion-maximal winning set.
    possible={bits:k for k,bits in candidates()}
    contains=lambda p,q:all(u<=v for u,v in zip(p,q,strict=True))
    return {k:mask for mask,k in possible.items() if not any(
        mask!=other and contains(mask,other) for other in possible)}


def lists(reverse=False):
    out=[]
    for t in ((3,2,1) if reverse else (1,2,3)):
        rows=paths(t)
        for n in range(2,25):
            assert weight(rows,n)==(n*(n-1))**t
        for j,q in enumerate(rows):
            out.append(dict(t=t,j=j,start=q.a,others=slug(q.b),path=slug(q.truth),w=q.w))
    out.sort(key=lambda r:(r["t"],r["j"]))
    return out


def pref_table():
    rows=paths(2)
    choices=prefix()
    counts=[]
    for key,mask in candidates():
        better=[k for k,o in choices.items() if all(x<=y for x,y in zip(mask,o,strict=True))]
        assert better
        counts.append(dict(key=key,mask=slug(mask),maximal=int(key in choices),
                       cover=min(better),**{"d"+str(j):v for j,v in enumerate(collected(rows,mask))}))
    return counts


def units(c,n):
    return sum(falling(n-1,k)*x for k,x in enumerate(c))


def change(c,base):
    # Coefficients in the nonnegative basis (n-base) falling k.
    # (n-1) falling l = sum C(l,k) (base-1) falling (l-k) (n-base) falling k.
    return tuple(sum(v*comb(l,k)*falling(base-1,l-k)
                 for l,v in enumerate(c) if l>=k) for k in range(len(c)))
