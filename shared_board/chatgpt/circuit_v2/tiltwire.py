"""TILTWIRE. Prove sensitivity statements from public letters alone."""
import argparse
import csv
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tiltwire_poly as u
import weighwire_grade as w
from pairwire import BASE,table

RULES=("types","label","moved")
P=(F(0),F(1))
R=(F(1),F(-1))
BASIS=tuple(u.prod([P]*i+[R]*(2-i))for i in range(3))


def units(plan,early):
    scans=w.load("ordinary",("n","mask"),early)
    ticks=w.load("intervention"if early else "timing",("n","mask"),early)
    out={}
    truth=w.g.truth()
    with (BASE/("pairwire_weigh_"+("previous"if early else "changes")+"_001.csv")).open()as h:
        taken={(int(r["seed"]),r["arm"],r["size"]):r for r in csv.DictReader(h)}
    for i,a in plan:
        scan={n:w.g.decode(q)for (n,_),q in scans[i,a].items()}
        n0=w.g.first_bad(scan,truth)
        assert n0 or not early
        for s,n in zip(w.SIZES,(n0 or 24,12)if early else(n0 or 24,12,14)):
            base=scan[n]
            edit=w.g.decode(ticks[i,a][n,32])
            diff=tuple(int(y==r)-int(x==r)for x,y,r in zip(base,edit,truth,strict=True))
            rec=taken[i,a,s]
            assert int(rec["n"])==n
            out[i,a,s]=(n,diff,rec)
    assert set(out)==set(taken)
    return out


def factors(deck,n,d,law):
    # Coefficients in execution-count order in the unscaled Bernstein basis.
    mult=[w.t.copies(t,n)for t in deck]
    b=[0]*3
    for r,y,k in zip(deck,d,mult,strict=True):
        degree=r["real"]+r["second"]
        if law=="moved" and not r["moved"]:continue
        b[degree]+=y*(1 if law=="types" else k)
    if law=="moved":
        assert not b[0]
        return (F(b[1],(n-1)**2),F(b[2]-b[1],(n-1)**2)),n
    m=9 if law=="types"else comb(n,2)**2
    p=()
    for q,t in zip(b,BASIS):p=u.plus(p,u.times((F(q,m),),t))
    return p,None


def direct(deck,n,d,t,law):
    top=total=0
    for r,e in zip(deck,d,strict=True):
        if law=="moved"and not r["moved"]:continue
        j=r["real"]+r["second"]
        a=t**j*(1-t)**(2-j)
        if law!="types":
            v=1
            for k in range(1,r["labels"]+1):v*=n-k
            assert not v%r["div"]
            a*=v//r["div"]
        top+=a*e
        total+=a
    assert total>0
    return top/total


def curve(deck,sample,law):
    den={}
    terms=[]
    for n,d,r in sample:
        p,k=factors(deck,n,d,law)
        if k:den[k]=(F(k),-1)
        terms.append((p,k))
    z=()
    for p,k in terms:
        z=u.plus(z,u.prod([p]+[q for j,q in den.items()if j!=k]))
    norm=u.prod([(len(sample),),*den.values()])
    for t in (F(1,2),F(1),F(1,71),F(17,31),F(14,15)):
        a=u.value(z,t)/u.value(norm,t)
        b=sum(direct(deck,n,d,t,law) for n,d,r in sample)/len(sample)
        assert a==b
        if t==F(1,2)or t==1 and law=="moved":
            field="both"if t==1 else law
            assert a==sum(F(r[field])for _,_,r in sample)/len(sample)
    return z,norm


def audit(tag,sample,law,deck):
    p,q=curve(deck,sample,law)
    (what,l,r,x,y,b),pieces=u.analyze(p)
    assert u.value(q,0)>0 and u.value(q,1)>0
    data=dict(**tag,law=law,count=len(sample),degree=len(p)-1,
              order_zero=l,order_one=r,left=x,right=y,
              roots=b,shape=what,positive=int(what=="plus"and not r),
              negative=int(what=="minus"and not r))
    for name,t in (("zero",F(0)),("half",F(1,2)),("one",F(1))):
        data[name]=str(u.value(p,t)/u.value(q,t))
    coeff=[dict(**tag,law=law,part=a,power=j,value=str(v))
           for a,poly in (("numerator",p),("denominator",q))for j,v in enumerate(poly)]
    cells=[dict(**tag,law=law,j=j,low=str(lo),high=str(hi),before=e,after=h)
           for j,(lo,hi,e,h)in enumerate(pieces)]
    return data,coeff,cells


def results(old,rev=False):
    inputs=w.t.make()
    seeds=range(101,113)if old else w.SEEDS
    records=units(product(seeds,w.MODES),old)
    briefs=[]
    polynomials=[]
    cells=[]
    for size,a in product(w.SIZES[:2]if old else w.SIZES,w.MODES):
        for b in range(1 if old else 4):
            ids=seeds[12*(b-1):12*b]if b else seeds
            group=[records[i,a,size]for i in ids]
            args=dict(study="earlier"if old else "new",size=size,arm=a,block=b)
            cuts=[]
            for law in RULES:
                result,c,v=audit(args,group[::-1]if rev else group,law,inputs)
                cuts.append(result)
                polynomials+=c
                cells+=v
            both=cuts[0]["positive"]*cuts[2]["negative"]
            for x in cuts:briefs.append(dict(**x,both=both))
            if not b and size=="first"and a=="tied":
                print(args,"all positive probabilities",both,[(t["shape"],t["roots"])for t in cuts])
                if old:
                    assert both and cuts[2]["order_zero"]==1
                    upper=F(0)
                    for n,d,r in group:
                        assert all(t["both"]if v else True for t,v in zip(inputs,d,strict=True))
                        k=F(r["label"])*n*n
                        upper+=k/(n-int(k>0))
                    assert upper/12==F(-5845823,110073600)
    return briefs,polynomials,cells


def main(args):
    a,b,c=results(True,args.reverse)
    if not args.earlier:
        x,y,z=results(False,args.reverse)
        a+=x
        b+=y
        c+=z
    mode="tilt_previous"if args.earlier else "tilt"
    table(mode+"_signs",a,args.write)
    table(mode+"_polynomials",b,args.write)
    if c:table(mode+"_roots",c,args.write)
    else:assert not (BASE/f"pairwire_{mode}_roots_001.csv").exists()
    print("curves",len(a),"interior roots",len(c))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    if not __debug__:raise RuntimeError("Enable assertions")
    main(parser.parse_args())
