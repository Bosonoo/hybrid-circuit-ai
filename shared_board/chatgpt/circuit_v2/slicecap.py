"""Finite cap inequalities supplementary to ROWSLICE. Integers set each endpoint."""
from fractions import Fraction as F
from math import comb, lcm
from pathlib import Path
import argparse
import csv
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rowslice_bits import bounds, ceil_bits
from rowload import csv_file


def counts(L,r,a,b):
    assert 0<r<L and 0<a<b<1
    x,y=F(a)*r,F(b)*(L-r)
    if x.denominator!=1 or y.denominator!=1:
        raise ValueError("nonintegral blocks")
    return int(x),int(y),lcm(F(a).denominator,F(b).denominator)


def cycle(L,r,a,b):
    """Each index occurs in the same number of rows within its block."""
    k,j,q=counts(L,r,a,b)
    return tuple(tuple(int((i-h*k)%r<k) for i in range(r))+
                 tuple(int((i-h*j)%(L-r)<j) for i in range(L-r)) for h in range(q))


def coeffs(L,r,k,m):
    """Sum unnormalised hinge values and obtain the top coefficient.

    H counts all r-subsets according to their overlap with one m-set.
    Adjacent hypergeometric counts are integers before normalization.
    """
    assert 0<=k<=min(r,m) and L-m>=r-k
    top=comb(m,k)*comb(L-m,r-k)
    val=top
    num=top
    for i in range(k,max(0,r+m-L),-1):
        val,rem=divmod(val*i*(L-m-r+i),(m-i+1)*(r-i+1))
        assert rem==0 and val>0
        num+=(k+2-i)*val
    return num,top


def aligned(L,r,a,b):
    a,b=F(a),F(b)
    k,j,q=counts(L,r,a,b)
    m=k+j
    hinge,top=coeffs(L,r,k,m)
    total=comb(L,r)
    prob=F(top,total)
    assert prob==F(comb(r,k)*comb(L-r,j),comb(L,m))
    z=a*(1-b)/((1-a)*b)
    low=F(total,hinge)
    high=(3*q*L*total+top-1)//top
    assert 0<z<1 and (1-z)**2/prob<=low<=1/prob
    assert high-1<3*q*L/prob<=high
    bits_lo=max(ceil_bits(L),ceil_bits((low.numerator+low.denominator-1)//low.denominator))
    bits_hi=min(ceil_bits(total),ceil_bits(high))
    assert bits_lo<=bits_hi
    return dict(k=k,j=j,m=m,q=q,cap_lower=bits_lo,depth_upper=bits_hi)


def table(reverse):
    base=list(csv.DictReader((HERE/"metrics"/"rowslice_bits_001.csv").read_text().splitlines()))
    assert tuple(int(x["length"]) for x in base)==tuple(2**a for a in range(3,15))
    out=[]
    for row in (base[::-1] if reverse else base):
        L=int(row["length"])
        r=L//4
        a,b=F(1,4),F(1,2)
        old=bounds(L,r,a,b)
        assert {k:str(v) for k,v in old.items()}==row
        if L>8:
            prod=aligned(L,r,a,b)
            assert prod["q"]==4
            low=max(prod["cap_lower"],old["lower"])
            high=min(prod["depth_upper"],old["upper"])
        else:
            prod=dict(k=-1,j=-1,m=-1,q=-1,cap_lower=-1,depth_upper=-1)
            assert b-r*(b-a)==0 and old["lower"]==old["upper"]==3
            low=high=3
        assert low<=high
        out.append(dict(length=L,old_lower=old["lower"],old_upper=old["upper"],
                        **prod,lower=low,upper=high))
    return sorted(out,key=lambda x:x["length"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--reverse",action="store_true")
    args=ap.parse_args()
    data=table(args.reverse)
    csv_file(data,HERE/"metrics"/"slicecap_bits_001.csv",args.write)
    print([(z["length"],z["lower"],z["upper"]) for z in data])
