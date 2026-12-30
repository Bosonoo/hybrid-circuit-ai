"""WEIGHWIRE. Public exact grading, including the older selection deck."""
import argparse
import itertools
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from math import comb
import csv
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import midwire_grade as g
import tideway_grade as t
from pairwire import BASE,table

SEEDS=tuple(range(201,237))
MODES=g.ARMS
SIZES=("first","twelve","fourteen")
LAWS=("types","label","moved","both")
J=range(36)


def load(name,keys=(),old=False):
    if old:
        return g.collection(name,*keys)
    data={(i,a):{}for i,a in product(SEEDS,MODES)}
    src=sorted(BASE.glob("pairwire_weigh_"+name+"_?_001.csv"))
    assert 1<=len(src)<=3
    for k,path in enumerate(src,1):
        assert path.name==f"pairwire_weigh_{name}_{k}_001.csv"
        with path.open(encoding="ascii",newline="")as f:
            rows=list(csv.DictReader(f))
        assert 1<=len(rows)<=4000 and (k==len(src) or len(rows)==4000)
        for v in rows:
            d=data[int(v["seed"]),v["arm"]]
            ix=tuple(int(v[z])for z in keys)
            assert ix not in d
            d[ix]=v
    assert all(data.values())
    return data


def scheme(n,deck):
    assert n>=6 and len(deck)==36
    w=[t.copies(d,n) for d in deck]
    qs=([1]*36,w,[x*d["moved"] for d,x in zip(deck,w)],
        [x*d["moved"]*d["both"] for d,x in zip(deck,w)])
    assert tuple(map(sum,qs))==(36,4*comb(n,2)**2,(2*n-1)*(n-1)**2,(n-1)**3)
    return dict(zip(LAWS,qs,strict=True))


def mass(e,h,s):
    gain=e-h
    loss=h-e
    return F(sum(s[j]for j in gain)-sum(s[j]for j in loss),sum(s))


def listing(errors):
    return "".join(f"{j:02d}"for j in sorted(errors))or "none"


def grade_one(n,y,scan,masks,profiles,deck):
    weights=scheme(n,deck)
    impact=[]
    e=g.errors(scan[n],y)
    h=g.errors(masks[n,32],y)
    changes={rule:mass(e,h,x) for rule,x in weights.items()}
    affected=dict(n=n,before=len(e),after=len(h),won=listing(e-h),lost=listing(h-e),
                  match=int(e-h=={19}and h-e=={7,15}),
                  **{k:str(z)for k,z in changes.items()})
    if profiles is not None:
        assert profiles[n,0]==scan[n] and profiles[n,8]==masks[n,32]
        for j in range(11):
            answers=profiles[n,j]
            assert all(a[0]==b[0] for a,b in zip(answers,scan[n]))
            after=g.errors(answers,y)
            impact.append(dict(n=n,j=j,correct=36-len(after),perfect=int(not after),
                               clean=int(bool(e)and not after),repair=len(e-after),
                               spoil=len(after-e),fixed19=int(19 in e-after),
                               lost19=int(19 in after-e),
                               **{u:str(mass(e,after,v))for u,v in weights.items()}))
        source,other=(impact[i]["clean"] for i in (9,10))
        mid=sum(1<<(j-1) for j in range(1,8)if impact[j]["clean"])
        affected.update(interior=mid,any_inner=int(bool(mid)),rescued=int(bool(h)and bool(mid)),
                        joint=impact[8]["clean"],opener=source,rest=other)
    return affected,impact


def compute(old=False):
    seeds=range(101,113)if old else SEEDS
    plans=tuple(product(seeds,MODES))
    fit=load("fits",old=old)
    long=load("panel",("j",),old)
    receipts=load("receipts",old=old)
    ordinary=load("ordinary",("n","mask"),old)
    timing=load("intervention"if old else "timing",("n","mask"),old)
    levels=None if old else load("profiles",("n","mask"))
    assert len({w[()]["course"]for w in fit.values()})==len(seeds)
    assert len({w[()]["initial"]for w in fit.values()})==len(plans)
    targets=g.long_cases()
    deck=t.make()
    answers=g.truth()
    assert tuple(x["truth"]for x in deck)==answers
    studies=[]
    curves=[]
    students=[]
    effects=[]
    for i,a in plans:
        v=fit[i,a][()]
        r=receipts[i,a][()]
        assert int(v["total"])==(211 if a=="slots"else 217)
        assert int(v["steps"])==512 and int(v["repeated"])==10
        assert v["course"]==fit[i,"tied"][()]["course"]
        for item,keys in [(v,"initial final course saves continued trace"),
                          (r,"tape choices evidence target")]:
            assert all(re.fullmatch("[0-9a-f]{64}",item[k]) for k in keys.split())
        for k in ("target","evidence"):
            assert r[k]==receipts[plans[0]][()][k]
        z=g.grade_long(long[i,a],targets)
        assert set(ordinary[i,a])=={(n,0)for n in range(6,25)}
        scan={n:g.decode(p)for (n,_),p in ordinary[i,a].items()}
        n0=g.first_bad(scan,answers)
        assert int(r["nstar"])==n0 and 0<=int(r["delta32"])<=108
        first=n0 or 24
        keys={first,12} if old else {first,12,14}
        taps={j for t0 in g.TAPS for j in (1<<t0,g.M^(1<<t0))}
        assert set(timing[i,a])==set(product(keys,taps))
        masks={k:g.decode(p)for k,p in timing[i,a].items()}
        g.check_anchors(scan,masks)
        programs=None
        tag=dict(seed=i,arm=a)
        comp=dict(**tag,nstar=n0,bad6=len(g.errors(scan[6],answers)),**z,delta32=r["delta32"])
        if levels is not None:
            assert set(levels[i,a])==set(product(keys,range(11)))
            programs={k:g.decode(p) for k,p in levels[i,a].items()}
            comp["distance"]=min(int(p["distance"])for p in levels[i,a].values())
            assert comp["distance"]>=0
        students.append(comp)
        tests=list(zip(SIZES,[first,12,14]))[:2 if old else 3]
        for dest,n in tests:
            shift,changes=grade_one(n,answers,scan,masks,programs,deck)
            studies.append(dict(**tag,size=dest,**shift))
            for case in changes:curves.append(dict(**tag,size=dest,**case))
            for j in g.TAPS:
                ok=g.score(scan,masks,answers,n,j)
                if dest=="first"and not n0:assert not ok["event"]
                effects.append(dict(**tag,size=dest,**ok))
    return students,studies,curves,effects


def summary(studies,old):
    results=[]
    for size in SIZES[:2 if old else 3]:
        for arm in MODES:
            data=[r for r in studies if r["arm"]==arm and r["size"]==size]
            assert len(data)==(12 if old else 36)
            for band in ([0]if old else [0,1,2,3]):
                part=data[12*(band-1):12*band] if band else data
                d={k:sum(F(x[k])for x in part)/len(part)for k in LAWS}
                yes=int(d["types"]>0 and d["moved"]<0)
                z=dict(arm=arm,size=size,band=band,count=len(part),
                       win=sum(int(x["after"]<x["before"])for x in part),
                       loss=sum(int(x["after"]>x["before"])for x in part),
                       match=sum(x["match"]for x in part),
                       **{k:str(v)for k,v in d.items()},reversal=yes)
                if not old:
                    for k in ("any_inner","rescued","joint","opener","rest"):
                        z[k]=sum(x[k] for x in part)
                if arm=="tied"and size=="first"and not band:
                    if old:assert yes and (z["win"],z["loss"],z["match"])==(8,4,4)
                    print("Earlier"if old else "Replication","primary signs",yes,
                          d["types"],d["moved"],"starts",len(part))
                results.append(z)
    return results


def independent(n,deck):
    # Uniform enumeration at a fixed opening. The auxiliary mapping
    # only uses order and coincidence of the two pairs.
    bins=Counter()
    flags=Counter()
    signatures={}
    for j,x in enumerate(deck):
        pairs=({x['a'],x['b']},{x['c'],x['d']})
        u,v=pairs
        k=(0 in u,0 in v,len((u&v)-{0}),x['real'],x['second'])
        assert k not in signatures
        signatures[k]=j
    choices=tuple(itertools.combinations(range(n),2))
    for p,q in product(choices,repeat=2):
        a,b=0 in p,0 in q
        count=sum(u!=0 and u in q for u in p)
        for r,s in product((0,1),repeat=2):
            j=signatures[a,b,count,r,s]
            h=g.act(0,*p,r)
            t1=g.act(h,*q,s)
            assert deck[j]["moved"]==int(h!=0 or t1!=0)
            assert deck[j]["both"]==r*s
            bins[j]+=1
            flags["active"]+=int(h!=0 or t1!=0)
    assert [bins[j]for j in J]==scheme(n,deck)["label"]
    assert flags["active"]==(2*n-1)*(n-1)**2
    return sum(bins.values())


def emit(write,early=False):
    seeds,points,curve,steps=compute(True)
    table("weigh_previous",points,write)
    table("weigh_previous_means",summary(points,True),write)
    if early:return
    seeds,points,curve,steps=compute()
    rows=summary(points,False)
    for key,data in (("starts",seeds),("changes",points),("curve",curve),
                     ("steps",steps),("means",rows)):
        table("weigh_"+key,data,write)
    deck=t.make()
    print(sum(independent(n,deck)for n in range(6,25)),"labeled histories at 19 sizes")


if __name__=="__main__":
    if not __debug__:raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--earlier",action="store_true")
    v=p.parse_args()
    emit(v.write,v.earlier)
