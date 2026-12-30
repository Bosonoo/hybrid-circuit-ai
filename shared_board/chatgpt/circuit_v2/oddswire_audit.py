"""ODDSWIRE. Separate reader for the discrete partition certificate.

The signer uses (z,g), an integer convolution and adaptive subdivision.
Here we instead read its output in distinct cells, use the earlier
SECONDWIRE probability-domain computation, enumerate all slope terms,
and verify the polynomial by interpolation. Run without -O.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from pathlib import Path
from time import monotonic
import csv
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from secondwire_opt import delta


def table(s):
    p=Path(__file__).resolve().parent/f"metrics/pairwire_odds_{s}_001.csv"
    return list(csv.DictReader(p.read_text(encoding="ascii").splitlines()))


def z(m,w):
    return (1+w)**m-F(5,4)-F(3,4)*m*w


@lru_cache(None)
def prob(m,w):
    return delta(m,w/(1+w),True)*(1+w)**m/4


@lru_cache(None)
def val(m,w):
    h=z(m,w)
    lead=(1+w)**m-2
    return (h,lead,lead-min(4*h,0)-prob(m,w))


def verify_box(row,a,b):
    def plus(m):
        lo=val(m,a)
        hi=val(m,b)
        return lo[0]>=0 and lo[1]>hi[2]
    def minus(m):
        lo=val(m,a)
        hi=val(m,b)
        return hi[0]<0 or hi[1]<lo[2]
    x,y=[int(row[n])for n in ('first','second')]
    if b<=F(88,1000):
        assert row['test']=='small'
        assert y>x>2 and plus(x)and minus(y)
        return
    assert a>=F(88,1000)
    central=b<=F(89,1000)
    if not central:assert a>=F(89,1000)
    assert row['test']==('middle' if central else 'upper')
    assert y==22 and 0<=x<2**20
    for j in range(3,23):
        if central and j==20:assert not(x>>(j-3)&1)
        elif x>>(j-3)&1:assert minus(j-1)
        else:assert plus(j)
    assert plus(y)
    # Direct slope check using every summand.
    assert z(y,a)>=1
    h=F(-1,2)
    for l in range(y):
        u,t=z(l,a),z(l,b)
        for j in range(y-l):
            e=min(1,max(0,u-j))-min(1,max(0,t-j-1))
            if e>0:h+=e*comb(y-l-1,j)*a**(j+1)
    assert h>0


def polynomial():
    a,b=F(88,1000),F(89,1000)
    assert z(20,a)>0 and z(11,a)>0
    # No threshold inside the full interval. The exponent in the product
    # w**(j+1) z(l,w) is at most 20 when j<=19-l.
    for l in range(20):
        for j in range(21-l):
            assert z(l,b)<=j or z(l,a)>=j
    c={int(x["degree"]):int(x["coefficient"])for x in table("coeff")}
    assert sorted(c)==list(range(21))
    def calc(w):return sum(c[j]*w**j for j in c)
    for t in range(21):
        w=a+(b-a)*t/20
        assert calc(w)==prob(20,w)
    # Sharper derivative bound with a finer partition than in the signer.
    for i in range(128):
        u=a+(b-a)*i/128
        v=a+(b-a)*(i+1)/128
        assert sum(min(u**(j-1)*j*c[j],v**(j-1)*j*c[j])for j in range(1,21))>F(5,2)
    x,y=F(8094197828257,10**14),F(8094197828258,10**14)
    assert calc(x/(1-x))<0<calc(y/(1-y))
    assert val(11,a)[1]>val(11,b)[2]


def main(reverse):
    t=monotonic()
    polynomial()
    rows=table("boxes")
    last=F(1,100)
    for row in rows:
        a,b=(F(int(row[x]),10**9)for x in ("a","b"))
        assert a==last and a<b<=1
        last=b
    assert last==1
    for row in rows[::(-1 if reverse else 1)]:
        a,b=(F(int(row[x]),10**9)for x in ("a","b"))
        verify_box(row,a,b)
    print("Accepted",len(rows),"intervals using",prob.cache_info().currsize,
          "probability-domain endpoint values in",round(monotonic()-t,3),"s")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    assert sys.argv[1:] in ([],["--reverse"])
    main(bool(sys.argv[1:]))
