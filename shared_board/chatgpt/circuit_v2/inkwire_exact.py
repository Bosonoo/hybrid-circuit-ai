"""INKWIRE. Exact tangent construction used in the genericity proof.

This independently simulates the linearized site dynamics, then checks
the closed form using a finite polynomial identity test. There is no
claim that the fitted real circuits use these particular parameters.
"""
import argparse
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from smoothwire import layers
from pairwire import table


def response(r,x,j):
    """After dividing by common powers of 1/2, a marked site copies
    twice the mean on each of three pulses. Background stays zero.
    Represent each derivative with a shared positive integer denominator.
    Accept formal frequencies too. No positive mass is required for tests
    of a polynomial identity outside the physical range."""
    opening,events=layers(r,"even",tuple(j>>i&1 for i in range(r)))
    state=[int(i==opening) for i in range(2*r+2)]
    twice=2*x
    a,b=twice.numerator,twice.denominator
    scale=1
    for u,v in events:
        for _ in range(3):
            q=a*sum(state)
            state=[b*t for t in state]
            state[u]=state[v]=q
            scale*=b
    return F(state[-2]-state[-1],scale)


def cross(r,x,reverse=False):
    return sum(((-1)**j.bit_count())*response(r,x,j) for j in
               (reversed(range(2**r)) if reverse else range(2**r)))/2**r


def kernel(x):
    u=2*x
    b=u+2*u**2
    a=b+4*u**3
    f=(a-2*b+2*a*b)/2
    assert f==-x+48*x**3+128*x**4+256*x**5
    return f


def check(r,reverse=False):
    # Degree at most 6r by direct enumeration, 5r on the formula side.
    # All points are physically allowed reciprocals and are distinct.
    sizes=tuple(range(2*r+2,8*r+3))
    assert len(sizes)==6*r+1
    den=2**(8*r+1)
    for n in (reversed(sizes) if reverse else sizes):
        x=F(1,n)
        d=cross(r,x,reverse)
        assert d==kernel(x)**r
        assert (d>0)==(n<=8 or r%2==0)
    top=12*F((-1)**r,den)
    return dict(r=r,terms=2**r,degree=6*r,points=len(sizes),
                histories=len(sizes)*2**r,c_num=top.numerator,c_den=top.denominator,
                sign8=int(r<=3),sign9=(-1)**r if r<=3 else 0)


def run(reverse=False,write=False):
    rows=[check(r,reverse) for r in (range(8,0,-1) if reverse else range(1,9))]
    assert kernel(F(1,8))>0>kernel(F(1,9))
    table("ink_identity",sorted(rows,key=lambda z:z["r"]),write)
    print(sum(z["histories"] for z in rows),"history evaluations")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    run(a.reverse,a.write)
