"""RIDGEWIRE. Audit the public erasures and simulate exact boundary noise."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations,product
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire_cases as fixtures
from pairwire import table
import ridgewire as rw


SIZES=((3,1),(4,1),(6,2),(7,2),(8,2),(9,3),(10,3),(11,3),(12,4),(13,4),
       (17,6),(20,7),(31,11))


def erasures():
    # Build all valid triples on seven sites. Erase the opener's first one
    # by a separate chronological implementation. Check each protocol's
    # publicly selected gaps against the true, unobserved support.
    groups={}
    for edges in product(combinations(range(7),2),repeat=3):
        counts=[0]*7
        special=True
        spent=[]
        for t,pair in enumerate(edges):
            h=int(special and 0 in pair)
            spent.append(h)
            for i in pair:
                if not(i==0 and special):counts[i]+=1<<t
            special=special and not h
        A=sum(q%2 for q in counts)
        B=sum((q//2)%2 for q in counts)
        C=sum(q%4==3 for q in counts)
        h=spent[2]
        for packed in (0,1):
            s=sum((0,1,4,2)[counts[i]%4]for i in edges[2])+7*packed*h
            args=(A,B,C,s,None if packed else h)
            q,lo,hi=rw.public_gaps(*args)
            assert rw.LO[lo-1]not in counts and rw.HI[hi-1]not in counts
            assert sum(t in (2,6,7,4)for t in counts)==q
            if args not in groups:groups[args]=[0,q,lo,hi,0]
            row=groups[args]
            assert row[1:4]==[q,lo,hi]
            row[0]+=1
            row[4]|=1<<h
    rows=[]
    for (A,B,C,s,h),(worlds,q,l,r,mask)in groups.items():
        assert (mask==3)==(s==8 and h is None and C==0 and B==2 and A==2)
        rows.append(dict(A=A,B=B,C=C,s=s,h=-1 if h is None else h,cases=worlds,
                         upper=q,low=l,reflect=r,possible_special=mask))
    assert sum(i['cases'] for i in rows)==2*21**3 and any(i['possible_special']==3 for i in rows)
    return sorted(rows,key=lambda s:tuple(s.values()))


def spacings(p,n):
    x=F(1,n)
    u=x*x/(p+1)
    checked=0
    plateaus=0
    for l,r in product((1,2,3),repeat=2):
        z=rw.Channel(p,0,0,0,l,p-r)
        potential=[(d,z.adjusted(d,x)*x) for d in range(p+1) if d not in (l,p-r)]
        assert potential[0][1]==0 and potential[-1][1]==p*x
        for (d,y),(e,t) in zip(potential,potential[1:]):
            assert t-y>=x+u
            checked+=1
        for d,y in potential:
            assert ((2*d-p)>0)==((2*y-p*x)>0) and ((2*d-p)<0)==((2*y-p*x)<0)
            for sign in (-1,1):
                assert z.partner(y+sign*x/2,x,0)==d
                plateaus+=1
    return dict(P=p,population=n,spacings=checked,tents=plateaus)


def assignments(k,m):
    plan=rw.build(k,m)
    p=plan.p
    assert p**m<=1<<k<(p+1)**m
    if p==7:
        assert plan.groups<m and 0<=k-plan.groups*3<=2
        assert sorted(rw.DIGIT7)==list(range(8))
        return dict(k=k,m=m,P=p,ordinary=1<<k,book=0,triple=8,digest="product")
    assert len(plan.book)==len(set(plan.book))==1+(1<<k)
    assert plan.book[-1]==(0,)*m
    for v,a in enumerate(plan.book[:-1]):
        for i,d in enumerate(a):
            t=(v>>(3*i))%8
            assert 0<=d<=p
            assert (2*d<=p if t in (0,1,5,3)else 2*d>=p)
            if d in (1,2,3):assert t==(1,5,3)[d-1]
            if p-d in (1,2,3):assert t==(2,6,7)[p-d-1]
    return dict(k=k,m=m,P=p,ordinary=1<<k,book=len(plan.book),triple=8,
                digest=sha256(str(plan.book).encode("ascii")).hexdigest())


def faults(pattern):
    if pattern<0:return lambda j,i:-1
    if pattern==0:return lambda j,i:1
    if pattern==1:return lambda j,i:1 if (j+i)%2 else -1
    if pattern==2:return lambda j,i:F(((j*17+5*i)%19)-9,9)
    return lambda j,i:1 if ((pattern-3)>>(j-1))&1 else -1


def scenarios(k,m):
    T=k+1
    if T==4 and m==1:
        for edges in product(combinations(range(3),2),repeat=4):
            w=fixtures.build(3,0,edges)[0]
            for mask in range(16):
                yield w,0,3+mask
    A=list(fixtures.paired(T))
    A.append(fixtures.build(2,1,[(0,1)]*T)[0])
    for anchor in (0,1,T//2,T-1):
        pairs=[(1+j%3,4+j%2)if j<anchor else (0,1) if j==anchor
               else (j%3,3+(j*5)%4) for j in range(T)]
        A.append(fixtures.build(7,0,pairs)[0])
    A.append(fixtures.build(5,0,[(1+j%2,3+j%2)for j in range(T)])[0])
    for w,tag in product(A,range(-1,3)):
        yield w,0 if tag<=0 else 10**(2 if tag==1 else 32),tag


def runs(k,m,idle,reverse):
    examples=list(scenarios(k,m))
    counts=scores=0
    digest=[]
    p=rw.build(k,m).p
    for words,extra,mask in (examples[::-1]if reverse else examples):
        truth=fixtures.forward(words,k+1)
        n=len(words)+extra
        strength=F(1,n*n*(p+1))
        stamp=[str(words),str(extra),str(mask)]
        for target,predicted in zip(truth[1:],rw.simulate(words,k,m,idle,faults(mask),extra),strict=True):
            label=target+(0,)*bool(extra)
            assert predicted==tuple(strength*(2*v-1)for v in label)
            stamp.append(str(predicted))
            counts+=m
            scores+=len(predicted)
        digest.append(sha256("|".join(stamp).encode("ascii")).digest())
    return dict(k=k,m=m,P=p,variable=idle,worlds=len(examples),receipts=counts,
                scores=scores,digest=sha256(b"".join(sorted(digest))).hexdigest())


def grade(reverse):
    def mapping(items,f):
        data=list(items)
        if reverse:data.reverse()
        out=[f(*e)for e in data]
        return out[::-1]if reverse else out
    return dict(ridge_gaps=erasures(),
                ridge_space=mapping(product([*range(7,35),47,64,127,256],[2,7,107,10**32]),spacings),
                ridge_book=mapping(SIZES,assignments),
                ridge_scores=mapping([(k,m,i)for k,m in SIZES for i in (0,1)],
                                     lambda k,m,i:runs(k,m,i,reverse)))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    start=monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    a=parser.parse_args()
    assert not (a.write and a.reverse)
    for name,rows in grade(a.reverse).items():
        table(name,rows,a.write)
        print({k:sum(r[k]for r in rows)for k in rows[0] if k in ("cases","book","spacings",
               "tents","worlds","receipts","scores")})
    print("Total seconds",round(monotonic()-start,4))
