"""Exact arithmetic controls on fixed-sum sections. No optimization library."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import comb, prod


@lru_cache(maxsize=128)
def peak(n, j):
    assert 0<=j<=n
    return F(n**n, j**j*(n-j)**(n-j))


def deficit(u, q):
    """2^(q J) when each coordinate of x has denominator dividing q."""
    return peak(len(u)*q,sum(u))/prod(peak(q,a) for a in u)


@lru_cache(maxsize=1024)
def vertices(d,total,q):
    m,a=divmod(total,q)
    res=[]
    for sel in combinations(range(d),m):
        for j in (range(d) if a else [-1]):
            if j in sel:
                continue
            res.append(tuple(q if i in sel else a if j==i else 0 for i in range(d)))
    assert len(res)==comb(d,m)*(d-m if a else 1)
    assert max(map(sum,res))==min(map(sum,res))==total
    return tuple(res)


def constants(d,total,q):
    m,r=divmod(total,q)
    if total in (0,d*q) or d==1:
        return 1,1
    if r==0:
        return 4*m*(d-m),d+1
    return 24*d*(d-1)*max(1,m*(d-1-m)),3*d*(d+1)


def dot(a,b):
    return sum(i*j for i,j in zip(a,b,strict=True))


def transfer(u,w,q):
    """Fix the fractional coordinate, increasing or preserving the score."""
    d=len(u)
    t=sum(u)
    m,r=divmod(t,q)
    assert r!=0
    order=sorted(range(d),key=lambda j:(-w[j],j))
    j=order[m]
    cur=list(u)
    if cur[j]<r:
        for i in order[m+1:]:
            gain=min(cur[i],r-cur[j])
            cur[i]-=gain
            cur[j]+=gain
    else:
        for i in order[:m]:
            gain=min(q-cur[i],cur[j]-r)
            cur[i]+=gain
            cur[j]-=gain
    assert cur[j]==r and sum(cur)==t and min(cur)>=0 and max(cur)<=q
    assert dot(cur,w)>=dot(u,w)
    y=tuple(cur[:j]+cur[j+1:])
    return j,y,tuple(w[:j]+w[j+1:])


def normals(d):
    for i in range(d):
        for sign in (-1,1):
            yield tuple(sign*int(i==j) for j in range(d))
    yield tuple(range(d))
    yield tuple(range(d-1,-1,-1))
    yield tuple([*range(0,d,2),*range(1,d,2)])
    yield (1,)*d
    yield tuple(j//2 for j in range(d))


def likelihood(u,v,q):
    """A product raised to q, omitting the common denominator q^(d q)."""
    return prod(a**b*(q-a)**(q-b) for a,b in zip(u,v,strict=True))


def ceil_root(power, q):
    """Smallest integer sample size at least the q-th root of power."""
    p,r=power.numerator,power.denominator
    l,h=0,1
    while h**q*r<p:
        h*=2
    while h-l>1:
        k=(l+h)//2
        if k**q*r<p:
            l=k
        else:
            h=k
    assert (h-1)**q*r<p<=h**q*r
    return h


def one(u,q,reverse=False):
    d=len(u)
    den=sum(u)
    A,B=constants(d,den,q)
    z=deficit(u,q)
    assert z>=1
    V=vertices(d,den,q)
    V=V[::-1] if reverse else V
    v=len(V)
    right=likelihood(u,u,q)
    above=sum(likelihood(u,y,q)>=right for y in V)
    assert above>0 and above**q*z<=(B*v)**q
    minimum=v
    caps=0
    W=tuple(normals(d))
    for w in (W[::-1] if reverse else W):
        score=dot(w,u)
        count=sum(dot(w,y)>=score for y in V)
        assert (count*A)**q*z>=v**q
        minimum=min(minimum,count)
        caps+=1
        if den%q:
            j,y,w2=transfer(u,w,q)
            # Verify the smaller section too, including the entropy loss.
            gap=deficit(y,q)
            assert gap<=z*(6*(d-1))**q
            small=vertices(d-1,sum(y),q)
            assert v==d*len(small)
            base=dot(y,w2)
            n2=sum(dot(yy,w2)>=base for yy in small)
            assert n2<=count
            aa,_=constants(d-1,sum(y),q)
            assert (n2*aa)**q*gap>=len(small)**q
    assert caps==2*d+5
    R=(d+1)*v.bit_length()+1
    size=ceil_root(z*(A*R)**q,q)
    # A second integer check without using ceil_root.
    assert F((size-1)**q,(A*R)**q)<z<=F(size**q,(A*R)**q)
    return (int(den%q!=0),caps,v,minimum,above,size)


def grid(d,q,reverse):
    rows=list(combinations_with_replacement(range(q+1), d))
    assert len(rows)==comb(q+d,q)
    table=[one(u,q,reverse) for u in (rows[::-1] if reverse else rows)]
    result=[]
    for frac in (0,1):
        data=[line for line in table if line[0]==frac]
        result.append(dict(d=d,q=q,fractional=frac,points=len(data),
                           directions=sum(r[1] for r in data),
                           inspected=sum(r[2]*(r[1]+1) for r in data),
                           sum_min=sum(r[3] for r in data),
                           sum_upper=sum(r[4] for r in data),
                           max_sufficient=max(r[5] for r in data)))
    return result
