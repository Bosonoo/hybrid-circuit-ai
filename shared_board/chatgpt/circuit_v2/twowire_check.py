"""TWOWIRE. A deterministic simulator and two certificates for short spans."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product,combinations
from pathlib import Path
import sys
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parent))

from pairwire import table
import twowire as tw
import twowire_confirm as confirm
import twowire_span as span


def inventory(q,s,repeats=2):
    return tuple(i for i in range(q)for _ in range(4 if i==0 else repeats if i<q-s else 1))


def contexts(q,s):
    # Enumerate all feasible pairs of local types appearing just after one
    # exchange and record whether those types can carry different colors.
    letters=inventory(q,s)
    symbols=[(a,m)for a in range(q)for m in range(2)]
    actual=set()
    for i,j in combinations(range(len(letters)),2):
        y=list(letters)
        y[i],y[j]=y[j],y[i]
        types=[(a,int(k in (i,j)))for k,a in enumerate(letters)]
        for u,v in combinations(range(len(letters)),2):
            if y[u]!=y[v]:
                pair=tuple(sorted((types[u],types[v])))
                assert pair[0]!=pair[1]
                actual.add(pair)
    wanted={(a,b)for a,b in combinations(symbols,2)if a[0]!=b[0] or a[0]<q-s}
    if q==2 and s==1:
        # An opener marked once is necessarily empty.
        wanted.remove(((0,0),(1,1)))
    assert actual==wanted
    return len(actual)


def panels(q,s):
    book=tw.make(q,s)
    z=set(tw.edges(q,s))
    assert len(z)==q*(q-1)//2+q-s
    touched=empty=same=0
    for S,(row,cut) in book.panels.items():
        pairs=[(a,b) for a,b in z if book.first[a]+book.first[b]==S]
        expected=[set()for _ in book.labels]
        for a,b in pairs:
            z.remove((a,b))
            for h in range(q):
                if h!=a and h!=b or h<q-s:expected[book.d(h,0)].add(h)
            expected[book.d(a,1)].add(b)
            expected[book.d(b,1)].add(a)
        assert all(u==({r} if r>=0 else set())for r,u in zip(row,expected,strict=True))
        touched+=sum(bool(u)for u in expected)
        if book.closed:
            if not expected[cut] or not expected[cut+1]:empty+=1
            else:
                assert expected[cut]==expected[cut+1]
                same+=1
            for x in (F(1,2),F(1,10**40)):
                t=x/(book.P+1)
                y=[book.signal(i,x,S)for i in range(book.P+1)]
                assert 0<=min(y)<=max(y)<=book.P
                assert all(y[j]-y[i]>=1+t for i,j in combinations(range(len(y)),2)
                           if row[j]!=row[i] and min(row[j],row[i])>=0)
    assert not z
    return dict(q=q,s=s,P=book.P,closed=int(book.closed),records=len(book.labels),
                merged=len(book.merged),first=max(book.first),sums=len(book.totals),
                uses=touched,unused=empty,identical=same,witnessed=contexts(q,s))


def tours(q,s,full):
    letters=inventory(q,s)
    possible=list(combinations(range(len(letters)),2))
    earlier=set()
    for i,j in possible:
        if (letters[i],letters[j]) in earlier:continue
        earlier.add((letters[i],letters[j]))
        seen=set()
        for a,b in possible:
            key=tuple(sorted((letters[v],int(v in (i,j)))for v in (a,b)))
            if key in seen:continue
            seen.add(key)
            if full or len(seen) in (1,2,4) or key[0][1]==key[1][1]==1:
                yield i,j,a,b


def verify(q,s,mode,reverse):
    book=tw.make(q,s)
    letters=inventory(q,s)
    extra=0 if mode=="full"else 10**22
    radius=F(1,2*book.P)*(1 if book.closed else 1-F(1,10**25))
    cases=list(tours(q,s,mode=="full"))
    trials=scores=0
    digests=[]
    for i,j,a,b in (cases[::-1]if reverse else cases):
        first=list(letters)+[0]*bool(extra)
        first[i],first[j]=first[j],first[i]
        final=first.copy()
        final[a],final[b]=final[b],final[a]
        for r,t in product((-1,1),repeat=2):
            one,two=tw.simulate(letters,(i,j),(a,b),book,r*radius,t*radius,extra)
            trials+=1
            for label,row in ((first,one),(final,two)):
                assert len(label)==len(row)
                for u,y in zip(label,row,strict=True):
                    assert len(y)==q
                    assert all(type(w)is F and (w>0 if h==u else w<0) for h,w in enumerate(y))
                    scores+=1
            digests.append(sha256(repr((i,j,a,b,r,t,one,two)).encode("ascii")).digest())
    return dict(q=q,s=s,p=book.P,closed=int(book.closed),mode=mode,
                histories=len(cases),trials=trials,symbols=scores,signs=scores*q,
                digest=sha256(b"".join(sorted(digests))).hexdigest())


def run(reverse,write):
    start=monotonic()
    def emit(name,rows):
        table("two_"+name,rows,write)
        print("Totals", {k:sum(r[k]for r in rows)for k in rows[0] if k in
              ("witnessed","uses","histories","trials","symbols","signs","nodes","leaves")},
              "seconds",round(monotonic()-start,3),flush=True)
    def each(parameters,f):
        jobs=list(parameters)
        if reverse:jobs.reverse()
        out=[f(*job)for job in jobs]
        return out[::-1]if reverse else out
    proof=span.generate(reverse)
    confirm.valid(proof[::-1]if reverse else proof,reverse)
    emit("proofs",proof)
    counts=each(((q,s)for q in range(2,19)for s in range(q)),panels)
    emit("book",counts)
    scenarios=[(q,s,"full")for q in range(2,6)for s in range(q)]
    scenarios+=[(q,s,"large")for q in (2,3,4,5,6,9)for s in range(q)]
    results=each(scenarios,lambda *a:verify(*a,reverse))
    emit("trials",results)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    assert not (a.write and a.reverse)
    run(a.reverse,a.write)
