"""Exhibits for the two-level problem, extending the six original tables.

Read only public CSV files. Check complementary overlap counts by a separate
forward recurrence and test all eligibility labels against unreduced inequalities.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import comb
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import slice_exhibits as base


def odd():
    data=[]
    seen=set()
    for x in base.rows("sliceshift_odd"):
        n=int(x["L"])
        assert n not in seen
        seen.add(n)
        r,m,k=(n-1)//4,7*(n-1)//16,(n-1)//16
        assert (r,m,k,k-1)==tuple(int(x[j]) for j in ("r","m","plus","minus"))
        count=comb(n-r,m)
        total=(k+1)*count
        for u in range(1,k+1):
            count,rem=divmod(count*(r-u+1)*(m-u+1),u*(n-m-r+u))
            assert rem==0
            total+=(k+1-u)*count
        assert count==comb(r,k)*comb(n-r,m-k)
        population=comb(n,m)
        hinge=base.upper_bit(F(population,total))
        assert hinge==int(x["hinge"])
        a,b=F(k-1,r),F(m-k+1,n-r)
        v=min(a-a*a,b-b*b)
        top=F(228*n*population,comb(r,k-1)*comb(n-r,m-k+1))/v**2
        mom=base.upper_bit(top)
        assert mom==int(x["moment"])
        l,h,u,w=[int(x[t]) for t in ("old_lower","old_upper","new_lower","new_upper")]
        assert max(l,hinge)==u<=w==min(h,mom)
        data.append([n,k,k-1,l,h,u,w])
    assert seen=={2**j+1 for j in range(5,15)}
    return base.integer_matrix(sorted(data))


def ranges():
    groups=((3,6),(7,10),(11,14),(15,17),(18,20))
    counts=Counter()
    seen=set()
    for row in base.rows("sliceshift_grid"):
        n,r=map(int,(row["L"],row["r"]))
        a,b=map(F,(row["a"],row["b"]))
        y=r*a+(n-r)*b
        m=int(y)
        i,j=map(int,(row["plus"],row["minus"]))
        assert 1<=r<n and 0<a<b<1 and m==int(row["m"])
        assert i-1<r*a<=i
        assert (r-j-1)*(n-y)<r*(1-a)*(n-m)<=(r-j)*(n-y)
        key=(n,r,a,b)
        assert key not in seen
        seen.add(key)
        def ok(z):
            return int(0<z<r and 0<m-z<n-r and n*z<r*m)
        left,right=ok(i),ok(j)
        assert (left,right)==(int(row["hinge"])!=-1,int(row["moment"])!=-1)
        grp=next(k for k in groups if k[0]<=n<=k[1])
        counts[grp,left,right]+=1
    assert seen=={(n,r,F(a,8),F(b,8)) for n in range(3,21) for r in range(1,n)
                  for a,b in combinations(range(1,8),2)}
    out=[]
    for g in groups:
        taps=[counts[g,i,j] for i,j in [(0,0),(1,0),(0,1),(1,1)]]
        out.append([str(g[0])+"–"+str(g[1]),sum(taps),*taps])
    return base.integer_matrix(out)


def moment_totals():
    nr=base.rows("sliceshift_moments")
    assert len(nr)==36
    assert sum(int(x["sets"]) for x in nr)==8544
    assert sum(int(x["subsets"]) for x in nr)==372228
    for row in nr:
        n,k=map(int,[row["n"],row["k"]])
        assert 0<k<n and comb(n,k)*int(row["sets"])==int(row["subsets"])
        assert F(row["least"])>=F(row["sign_floor"])==F(k*(n-k),n*n)**2/76


def collect():
    moment_totals()
    return dict(**base.collect(),ranges=ranges(),odd=odd())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    tab=collect()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        tables={k:v["data"] for k,v in figs.items() if "heads" in v}
        assert tables==tab
        print(len(tab),"tables match source measurements")
    else:
        print(json.dumps(tab))
