"""Integer bounds on the bits needed to index a ROWSLICE bank.

No log evaluations determine a ceiling. The lower bound uses data
processing. The upper bound counts labeled permutations and halfspaces.
Rounded entropy rates are for display only.
"""
from fractions import Fraction as F
from math import comb, lcm, log2


def floor_ratio(bits):
    """Greatest integer k with 2**k <= bits for a positive rational."""
    assert bits>0
    a,b=bits.numerator,bits.denominator
    k = a.bit_length()-b.bit_length()
    if k>=0:
        k -= int(a < b<<k)
    else:
        k -= int(a<<(-k) < b)
    assert F(2)**k<=bits<F(2)**(k+1)
    return k


def ceil_bits(n):
    assert type(n) is int and n>0
    return (n-1).bit_length()


def peak(n,k):
    """2**(n h(k/n)), evaluated as a fraction, with 0**0=1."""
    assert 0<=k<=n and n>0
    return F(n**n, k**k*(n-k)**(n-k))


def information_floor(L,r,a,b):
    """Lower bound on ceil(log_2 n), and scaling denominator."""
    assert 0<r<L and 0<=a<b<=1
    v,w=F(a)*r,F(b)*(L-r)
    s = lcm(v.denominator,w.denominator)
    k,l=int(s*v),int(s*w)
    # Scale all entropies together so the ratio is exact.
    rhs = comb(L,r)**s * peak(s*L,k+l) / (
          peak(s*L,s*r)*peak(s*r,k)*peak(s*(L-r),l))
    bits = -(floor_ratio(1/rhs)//s)
    assert F(2)**(s*(bits-1)) < rhs <= F(2)**(s*bits)
    return bits,s


def patterns(size,ones,flags):
    """Score one for 'ones' positions, plus a separate label per fractional site."""
    assert 0<=ones and 0<=flags and ones+flags<=size
    n = comb(size,ones)
    for j in range(flags):
        n *= size-ones-j
    return n


def upper(L,r,a,b):
    x,y=r*F(a),(L-r)*F(b)
    f,g=int(x.denominator>1),int(y.denominator>1)
    N = patterns(L,int(x)+int(y),f+g)
    G = patterns(r,int(x),f)*patterns(L-r,int(y),g)
    assert 0<G<=N
    # Fewer than 2**D bad events, each with chance <= exp(-D).
    D = L+(L+1)*ceil_bits(G+1)+1
    return (N*r*(L-r)*D + G-1)//G, N,G,D


def entropy(p):
    if p in (0,1):
        return 0.0
    return -float(p)*log2(float(p))-float(1-p)*log2(float(1-p))


def bounds(L,r,a,b):
    a,b=F(a),F(b)
    assert 0<r<L and 0<=a<b<=1
    rho=F(r,L)
    c=rho*a+(1-rho)*b
    rate=entropy(c)-rho*entropy(a)-(1-rho)*entropy(b)
    bits,scale=information_floor(L,r,a,b)
    upper_n, N,G,D = upper(L,r,a,b)
    lo=max(ceil_bits(L),bits)
    direct=comb(L,r)
    hi=min(upper_n,direct)
    if b-r*(b-a)>=0 or c*L<=1:
        hi=min(hi,L)
    assert lo<=ceil_bits(hi)
    return dict(length=L,r=r,a=str(a),b=str(b),c=str(c),
                rate=format(float(rate),'.12f'),entropy_scale=scale,
                entropy_lower=bits,dimension=ceil_bits(L),
                all=ceil_bits(direct),population=ceil_bits(N),
                conditional=ceil_bits(G),union_bits=D,
                sampled=ceil_bits(upper_n),lower=lo,upper=ceil_bits(hi))
