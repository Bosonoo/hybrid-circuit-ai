"""WAKEWIRE. Direct stopping penalty as a finite sum and its logarithmic limit."""
from fractions import Fraction as F
from math import comb
from hashlib import sha256
from pathlib import Path
from time import monotonic
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from wakewire_verify import read


def charge(m,a,b):
    assert 0<a<b and m>=0
    c=b-a
    x=c**m
    y=16*(b**m-x)-(12*m*a*c**(m-1) if m else 0)
    assert y>=0
    return x,y


def direct(t,q):
    u=F()
    for m in range(t):
        x,y=charge(m,q.numerator,q.denominator)
        rem=t-m-1
        for l in range(1,rem+1):
            z=min(y,x*(16*l-12))
            u+=q*comb(rem,l)*q**l*(1-q)**(rem-l)*F(z,q.denominator**m)
    return u


def finite(t,q,reverse=False):
    a,b=q.numerator,q.denominator
    c=b-a
    # The first part requires a binomial tail. Beyond it, the waiting
    # cost is smaller for every possible value of the prefix count.
    total=0
    for m in sorted(range(t-1),reverse=reverse):
        x,y=charge(m,a,b)
        v=t-m-1
        limit=min(v,(y+12*x)//(16*x))
        if limit==v:
            total+=x*((16*v*a)*b**(v-1)-12*(b**v-c**v))
        else:
            total+=y*(b**v-c**v)
            w=c**v
            for j in range(1,limit+1):
                w,r=divmod(w*(v-j+1)*a,j*c)
                assert not r
                total+=w*(x*(16*j-12)-y)
    return F(a*total,b**t)


def approach(t,q):
    assert t*q>=1
    x=t*q
    h=0
    while x*(1-q)>=1:
        x*=1-q
        h+=1
    assert x>=1 and x*(1-q)<1
    return h,16*q*(h+1)+16*x*(1-q)-28


def record(t,q,reverse):
    h,z=approach(t,q)
    v=finite(t,q,reverse)
    seal=sha256(f"{v.numerator:x}/{v.denominator:x}".encode("ascii")).hexdigest()
    scale=10**12
    return dict(t=t,q=str(q),h=h,true12=int(v*scale//1),
                approx12=int(z*scale//1),error12=int((v-z)*scale//1),digest=seal)


def main(opts):
    start=monotonic()
    small=0
    for r in read("online"):
        t,q=int(r["t"]),F(r["q"])
        if q==1:
            assert F(r["loss"])==0
        else:
            assert F(r["loss"])==direct(t,q)==finite(t,q,opts.reverse)
            small+=1
    sizes=[2**j for j in range(4,13)]
    rates=list(map(F,("1/10","1/4","1/2","3/4","9/10")))
    data=[record(t,q,opts.reverse) for q in sorted(rates,reverse=opts.reverse)
          for t in sorted(sizes,reverse=opts.reverse)]
    data.sort(key=lambda r:(F(r["q"]),r["t"]))
    table("wake_large",data,opts.write)
    print(small,"exact matches",len(data),"longer horizons",round(monotonic()-start,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    main(parser.parse_args())
