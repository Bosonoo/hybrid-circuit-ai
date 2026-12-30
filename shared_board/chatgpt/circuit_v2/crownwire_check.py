"""CROWNWIRE. Public book, omission and chronological end-to-end checks."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire_cases as cases
from pairwire import table
import crownwire as cw
from crestwire_check import scenarios,noise


def assignments(k,m):
    book,index=cw.letters(k,m)
    assert len(index)==len(book)==(1<<(k-m))+1
    assert book[-1]==(1,)*m
    counts=[0,0,0]
    for v,z in enumerate(book):
        assert index[z]==v
        for h,b in enumerate(z):
            assert b in (1,2*((v>>h)&1))
            counts[b]+=1
    return dict(k=k,m=m,prefixes=len(book),left=counts[0],middle=counts[1],right=counts[2],
                digest=sha256(str(book).encode("ascii")).hexdigest())


def check(k,m,mode,idle,regime,reverse):
    assert 5**m<=2**k<6**m
    deck=list(scenarios(k,m,mode))
    stamps=[]
    scored=ties=checks=pairs=found=0
    def monitor(P,sites,floor):
        nonlocal checks,pairs,found
        when=len(P.reports)
        if when<=P.r:return
        i=when-P.r-1
        on=[w for w in sites if w&(1<<when)]
        assert len(on)==2
        def validate(w):
            past=[t for t in range(P.r)if w&(2<<t)]
            if w&1 and not past:v=1<<P.r
            else:v=sum(1<<s for s in past[int(w&1):])
            mask=sum(1<<s for s in range(i)if w&(2<<(P.r+s)))
            return v,mask
        if i<m:
            alive={3+P.book[validate(w)[0]][i]for w in on}
            assert P.skips[i] not in alive
            checks+=1
            found+=len(alive)==1
        for w,y in (on,on[::-1]):
            mine=validate(w)
            P.low=P.x
            assert P.read(*mine,i)==validate(y)
            assert P.low>=floor
            pairs+=1
    for w,extra,pat in (deck[::-1] if reverse else deck):
        truth=cases.forward(w,k+1)
        n=len(w)+extra
        K=17 if pat==1 else 1
        t=min(F(K,n),F(1,2))/6
        s=dict(clean=1,half=F(1,2),small=F(1,10**27),closed=0,beyond=-t/2)[regime]
        floor=(s+t)/(2*n)
        predictions=cw.simulate(w,k,m,idle,noise(pat),extra,K,regime,monitor)
        item=[str(w),str(pat),str(extra)]
        for y,goals in zip(predictions,truth[1:],strict=True):
            expected=goals+(0,)*bool(extra)
            for actual,bit in zip(y,expected,strict=True):
                assert actual*(2*bit-1)>=floor
                ties+=abs(actual)==floor
                scored+=1
            item.append(str(y))
        stamps.append(sha256("|".join(item).encode("ascii")).digest())
    return dict(k=k,m=m,mode=mode,idle=idle,regime=regime,
                histories=len(deck),gaps=checks,unanimous=found,partners=pairs,
                scores=scored,equal=ties,digest=sha256(b"".join(sorted(stamps))).hexdigest())


def grade(reverse):
    sizes=[(5,2),(7,3),(10,4),(12,5),(14,6),(15,6),(17,7),(18,7)]
    if reverse:sizes.reverse()
    books=[]
    results=[]
    for k,m in sizes:
        books.append(assignments(k,m))
        for idle in ((1,0)if reverse else (0,1)):
            decks=[("examples",v) for v in ("clean","half","small","closed","beyond")]
            if k==5:decks.append(("three","closed"))
            for mode,regime in (decks[::-1]if reverse else decks):
                results.append(check(k,m,mode,idle,regime,reverse))
    if reverse:
        results.reverse()
        books.reverse()
    return books,results


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    args=parser.parse_args()
    assert not(args.write and args.reverse)
    t=monotonic()
    books,records=grade(args.reverse)
    table("crown_books",books,args.write)
    table("crown_scores",records,args.write)
    print({k:sum(r[k]for r in records)for k in
           ("histories","gaps","unanimous","partners","scores","equal")})
    print("Seconds",round(monotonic()-t,3))
