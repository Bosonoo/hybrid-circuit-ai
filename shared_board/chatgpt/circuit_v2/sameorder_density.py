"""A common paired-hit matrix on four corners. No trained observations.

The integer identity S = h * number_of_ones follows from the cycle
packing in SAMEORDER_DENSITY.md. Check the other cost by two counts, and
verify a feasible shared order and equal lower bound in the same units.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb


def rectangle_masks(d,e):
    return [sum(1<<(x*e+y) for x,y in product(a,b))
            for a,b in product(combinations(range(d),2),combinations(range(e),2))]


def collisions(d,e,rows):
    # Sampling all four values independently, including repetition.
    return sum((x&y).bit_count()**2 for x in rows for y in rows)


def census(d,e,reverse=False):
    h=(d-1)*(e-1)
    n=d*e*h
    supply=rectangle_masks(d,e)
    assert len(supply)*4==n
    maxgap=-1
    winners=0
    sums=Counter()
    by_size=defaultdict(Counter)
    cases=range(1<<(d*e))
    for pattern in (reversed(cases) if reverse else cases):
        m=pattern.bit_count()
        rows=[(pattern>>(x*e))&((1<<e)-1) for x in range(d)]
        cycles=sum(comb((a&b).bit_count(),2) for a,b in combinations(rows,2))
        direct=sum(pattern&t==t for t in supply)
        assert cycles==direct
        shared=m*h
        local=4*cycles
        gap=shared-local
        assert 0<=4*gap<=3*(n-local)
        assert (4*gap==3*(n-local))==(m>=d*e-1)
        all_four=collisions(d,e,rows)
        assert 0<=all_four-local<=(d*e)**2-n
        assert (d*e)**2*all_four>=m**4
        if gap>maxgap:
            maxgap,winners=gap,1
        elif gap==maxgap:
            winners+=1
        sums[m]+=gap
        by_size[m][cycles]+=1
    # Verify the distribution-free polynomial identity under independent
    # random bits coefficient by coefficient, for any Bernoulli probability.
    for m in range(d*e+1):
        assert sum(by_size[m].values())==comb(d*e,m)
        total_ones=h*m*comb(d*e,m)
        slots_filled=comb(d*e-4,m-4) if m>=4 else 0
        assert sums[m]==total_ones-n*slots_filled
    return (d,e,n,len(cases),maxgap,winners,str(Fraction(maxgap,4*n))),by_size


def directly(d,e):
    # Explicit ordering and disjoint cycles with capacity h.
    h=(d-1)*(e-1)
    for mask in range(1<<(d*e)):
        arcs={}
        for x,y in product(range(d),range(e)):
            if mask>>(x*e+y)&1:
                vertices=[x,2*d+y,d+x,2*d+e+y]
                for a,b in zip(vertices,vertices[1:]+vertices[:1],strict=True):
                    assert (a,b) not in arcs
                    arcs[a,b]=h
        order=[*range(d),*range(2*d,2*d+e),*range(d,2*d),*range(2*d+e,2*d+2*e)]
        paid=sum(w for (a,b),w in arcs.items() if order.index(a)>order.index(b))
        assert paid==h*mask.bit_count() and 4*paid==sum(arcs.values())
        direct=sum(all(mask>>(x*e+y)&1 for x,y in product(xs,ys))
                   for xs,ys in product(permutations(range(d),2),permutations(range(e),2)))
        assert direct==4*sum(mask&t==t for t in rectangle_masks(d,e))


def fraction_ceiling(q):
    return -(-q.numerator//q.denominator)


def limiting(d):
    # alpha is column weight in expectation. On each [k,k+1] the
    # least achievable mean pair occupancy is affine in alpha.
    assert d>=2
    best=Fraction(-1)
    for k in range(d):
        lo=Fraction(k*(k-1),d*(d-1))
        slope=Fraction(2*k,d*(d-1))
        crossing=k+(Fraction(d-1,4*k)-lo)/slope if k else Fraction(1)
        alpha=max(Fraction(k),min(Fraction(k+1),crossing))
        b=lo+slope*(alpha-k)
        ratio=(alpha/d-b*b)/4
        if ratio>best:
            best,a,pair=ratio,alpha,b
    return best,a,pair


def finite_bound(d,e,m):
    """Minimum total pair occupancy and integer Jensen for row intersections."""
    k,f=divmod(m,e)
    pairs=comb(d,2)
    common=e*comb(k,2)+f*k
    v,w=divmod(common,pairs)
    least=pairs*comb(v,2)+w*v
    return m*(d-1)*(e-1)-4*least


def limits():
    for d in range(2,21):
        best,a,b=limiting(d)
        k=int(a)
        w=a-k
        # Choose a random subset of either size from d labels.
        q0=sum(p*Fraction(l,d) for p,l in ((1-w,k),(w,k+1)))
        q2=sum(p*Fraction(comb(l,2),comb(d,2)) for p,l in ((1-w,k),(w,k+1)))
        assert (q0-q2**2)/4==best and q2==b and 0<=q2<=q0<=1
        for e in (2,3,4,7,12,30,67):
            n=d*(d-1)*e*(e-1)
            bound=max(finite_bound(d,e,m) for m in range(d*e+1))
            assert fraction_ceiling(4*n*best)<=bound<=4*n*(best+Fraction(1,16*(e-1)))
        if d==2:
            assert (best,a,b)==(Fraction(9,64),Fraction(5,4),Fraction(1,4))
    for e in range(2,120):
        values=[finite_bound(2,e,m) for m in range(2*e+1)]
        opt=[j-e for j,v in enumerate(values) if v==max(values)]
        assert opt==[j for j in range(e+1) if abs(4*j-e-1)<=2]
        assert all(max(values)==(e+t)*(e-1)-2*t*(t-1) for t in opt)


def run(reverse=False):
    limits()
    lines=[]
    for d,e in product(range(2,5),repeat=2):
        row,items=census(d,e,reverse)
        n=row[2]
        ceiling=max(finite_bound(d,e,m) for m in range(d*e+1))
        for m,p in items.items():
            assert m*(d-1)*(e-1)-4*min(p)<=finite_bound(d,e,m)
        assert fraction_ceiling(4*n*limiting(d)[0])<=row[4]<=ceiling
        if d==2:
            assert row[4]==ceiling and row[5]==sum(comb(e,t)*2**(e-t)
                        for t in range(e+1) if abs(4*t-e-1)<=2)
        if d*e<=9:
            directly(d,e)
        other,j=census(e,d,not reverse) if d<e else (None,None)
        if other:
            assert other[2:]==row[2:] and items==j
        if d<=e:
            lines.append(row)
    return lines


if __name__=="__main__":
    import sys
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reverse",action="store_true")
    args=cli.parse_args()
    print("d e assignments patterns max_gap achievers ratio")
    for row in run(args.reverse):
        print(*row)
    print("fixed d, limit, alpha, pair")
    for d in range(2,13):
        print(d,*limiting(d))
