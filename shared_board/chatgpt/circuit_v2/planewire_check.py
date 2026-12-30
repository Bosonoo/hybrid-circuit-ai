"""PLANEWIRE. Verify terminal inequalities symbolically and replay exact channels."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product,combinations
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire_cases as mk
from pairwire import table
import planewire as p


def snapshots():
    # Independently reconstruct every retained type and its multiplicity.
    rows={}
    for i,j in product(combinations(range(6),2),repeat=2):
        w,h=mk.build(6,0,[i,j])
        def level(v):
            if not v%2:return (3,2,4,1)[v//2]
            return (0,3,3,4)[v//2]
        labs=[level(u)for u in w]
        counts=tuple(labs.count(t)if t!=3 else 0 for t in range(5))
        key=int(0 in i),int(0 in j),len(set(i)&set(j))
        obs=counts,labs[h[-1]]
        assert rows.setdefault(key,obs)==obs
    assert len(rows)==9
    return rows


def certify():
    rows=snapshots()
    assert rows=={q:(t,h)for q,t,h in p.metadata()}
    for seq,(key,h,z,beta,drift,left,rights)in enumerate(p.BOOK):
        c,g=rows[key]
        assert h==g
        special=sum(c)
        assert drift==beta+sum(n*F(3-j,4)for j,n in enumerate(c))
        R=-special*beta
        assert special>0 and len(z)==5
        for d in range(5):
            # Endpoints of the affine inequalities on [0,1/2].
            for x in (F(0),F(1,2)):
                for active in (0,1):
                    v=F(d if active else 4-d,4)+x*(beta*int(d==3)+active*p.A*z[d])
                    assert 0<=v<=1
        for d in range(5):
            if d==h or not(c[d] or d==3):continue
            for f in range(5):
                if not(f==3 or c[f]>int(d==f)):continue
                # Distance to the boundary in the least favorable direction
                # after factoring out x. Each term below is affine in x.
                mod=R+p.A*(z[d]+z[f])
                u=F(f-h,2)
                if f==h:ineq=[(left-F(1,4),mod),(rights[d]-F(1,4),-mod)]
                elif f<h:ineq=[(-u-F(1,4)-left,-mod)]
                else:ineq=[(u-F(1,4)-rights[d],mod)]
                for a,b in ineq:
                    assert a>=0 and a+b/2>=F(1,64)
                yield dict(setting=seq,a=key[0],b=key[1],c=key[2],holder=h,
                           receiver=d,partner=f,offset32=int(32*mod),
                           left4=int(4*left),right4=int(4*rights[d]),
                           tight=sum(int(a==0 and b==F(1,32))for a,b in ineq))


def real_worlds():
    # Every occupied site besides the original one is incident to one
    # of six previous or current marks.
    seen=set()
    for events in product(combinations(range(7),2),repeat=3):
        w,_=mk.build(7,0,events)
        seen.add(tuple(sorted(v for v in w if v)))
    return sorted(seen)


def evaluate(pad,reverse):
    cases=real_worlds()
    noise=list(product((-1,1),repeat=3))+[(F(1,3),0,F(-3,4))]
    order=list(product(cases,noise))
    vals=ties=0
    stamps=[]
    for row,err in (order[::-1]if reverse else order):
        history=mk.forward(row,3)
        out=p.simulate(row,err,pad)
        n=len(row)+pad
        for signs,bits in zip(out,history[1:],strict=True):
            for z,b in zip(signs,bits+(0,)*bool(pad),strict=True):
                assert z*(b*2-1)>=F(1,32*n*n)
                vals+=1
                ties+=abs(z)==F(1,32*n*n)
        stamps.append(sha256(str((row,err,out)).encode("ascii")).digest())
    return dict(extra=pad,worlds=len(cases),runs=len(order),scores=vals,equalities=ties,
                digest=sha256(b"".join(sorted(stamps))).hexdigest())


def obstruction(k):
    # S at an inner position has two different neighbors. Any two distinct
    # ordinary words can be realized without touching S. At an extreme rank
    # use the same ordinary word twice at different sites instead.
    pairs=duplicates=0
    for a in range(1<<k):
        for b in range(a,(1<<k)):
            edges=[]
            for i in range(k):
                A=(a>>i)&1
                B=(b>>i)&1
                edges.append((1 if A else 3,2 if B else 4))
            w,h=mk.build(6,0,edges)
            assert w[0]==1 and w[1]==2*a and w[2]==2*b and w[5]==0 and h[-1]==0
            if a==b:duplicates+=1
            else:pairs+=1
    return dict(k=k,distinct=pairs,copies=duplicates)


def grade(reverse):
    sets=[0,1,69,10**27]
    hist=[evaluate(pad,reverse)for pad in (sets[::-1]if reverse else sets)]
    checks=[obstruction(k)for k in (range(9,0,-1)if reverse else range(1,10))]
    return dict(plane_cases=list(certify()),plane_full=hist[::-1]if reverse else hist,
                plane_converse=checks[::-1]if reverse else checks)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    a=cli.parse_args()
    assert not(a.write and a.reverse)
    start=monotonic()
    for name,rows in grade(a.reverse).items():
        table(name,rows,a.write)
        print({k:sum(t[k]for t in rows)for k in rows[0] if k in
               ("copies","distinct","tight","runs","scores","equalities")})
    print("Seconds",round(monotonic()-start,3))
