"""TILTTHREE. Rational verification of phase constants and polygon."""
from fractions import Fraction as F
from itertools import product
from math import factorial

Z = 10**24


def log_int(n, terms=60):
    t = F(n-1, n+1)
    assert 0 < t < 1
    lo = 2*sum(t**k/k for k in range(1,2*terms,2))
    k = 2*terms+1
    return (lo, lo+2*t**k/(k*(1-t*t)))


def integer_pair(lo, hi):
    return (int(lo*Z), int(hi*Z)+1)


def constants():
    l,u = log_int(2)
    L,U = log_int(3)
    a = (2-1/l, 2-1/u)
    b = ((3*L-2)/u-1, (3*U-2)/l-1)
    x = tuple(2*(s+t)/3 for s,t in zip(a,b))
    y = tuple((2+2*s+t)/4 for s,t in zip(a,b))
    assert 0 < a[0] < a[1] < b[0] < b[1] < x[0] < x[1] < y[0] < y[1] < 1
    sl, sh = b[0]-a[1], b[1]-a[0]
    assert sh < b[0]/2 and 1-sh > F(1,2)
    assert 2*sl-1 > F(-38,100) and 2*(1-sl)-b[0] < F(51,100)
    assert 1-b[0] < F(131,1000) and F(1,2)+a[1]-y[0] < y[0]-b[1]
    assert 0 < y[0]-b[1] < y[1]-b[0] < F(1,3)
    def area(b,x,y):
        return 3*(1-b)**2/4-3*(1-x)**2/8-(1-y)**2/3
    limits = integer_pair(area(b[1],x[0],y[0]),area(b[0],x[1],y[1]))
    assert 118749485089994*Z//10**16 < limits[0] < limits[1] < 118749485089995*Z//10**16
    e = sum(F(1,factorial(i)) for i in range(31))
    # First omitted term 1/31!, then successive ratios at most 1/32.
    upper = e+F(32,31*factorial(31))
    assert F(5013788920342594,10**16)**4 < e**4/864
    assert upper**4/864 < F(5013788920342595,10**16)**4
    return integer_pair(*a), integer_pair(*b), limits


def experiment(n=256):
    # The integers represent multiples of 1/Z. Evaluate signs at all corners
    # of the parameter rectangle. Each required inequality is affine in A,B.
    a,b,area = constants()
    assert Z % (2*n) == 0
    hits = 0
    for i,j in product(range(n),repeat=2):
        t,u = [(2*k+1)*Z//(2*n) for k in (i,j)]
        z = (2*u-t)%Z
        expected = set()
        for A,B in product(a,b):
            S = B-A
            score = 2*B+min(2*z,Z-z)
            # No equalities on the finite grid.
            assert score != 2*min(t,A+min(u,Z-u))
            raw = score < 2*min(t,A+min(u,Z-u))
            interior = (t > B and 4*u > max(4*B-2*t,2*S+t)
                        and 6*u < min(6*t-3*B,2*(Z+t-S)))
            assert raw == interior
            expected.add(raw)
        assert len(expected) == 1
        hits += expected.pop()
    return a,b,area,hits


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print("A, B, area in units 10^-24 followed by strict grid wins")
    print(experiment())
