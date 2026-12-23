"""Recount the published WISHBONE role and response outcomes using NumPy."""
from pathlib import Path
from collections import Counter
import csv
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wishbone_grade as g


def rows(kind,**fields):
    for file in sorted((Path(__file__).resolve().parent/"metrics").glob("wishbone_"+kind+"_*.csv")):
        with file.open(encoding="utf-8-sig",newline="")as stream:
            for q in csv.DictReader(stream):
                if all(q[k]==str(v)for k,v in fields.items()):yield q


def same(old,new):
    assert {(k,q)for k,q in new.items()if str(q)!=old.get(k)}==set(),(old,new)


def one(kind,**key):
    q,=rows(kind,**key)
    return q


def check():
    seen=set()
    packs=list(rows("decks"))
    for p in packs:
        assert int(p["shared"])==0 and int(p["forms"])>int(p["fitted"])>=int(p["unique"])
    assert packs
    total=0
    gain=Counter()
    for v in rows("verified"):
        arm=v["arm"]
        i=int(v["seed"])
        key=dict(seed=i,arm=arm)
        assert (i,arm)not in seen
        seen.add((i,arm))
        main=one("fits",**key)
        assert main["final"]==v["model"]and main["steps"]=="1024"
        steps=list(rows("steps",**key))
        assert [int(z["step"])for z in steps]==list(range(1,1025))
        for z in steps:
            assert all(np.isfinite(float(q))for k,q in z.items()if k!="arm")
        assert all(float(steps[0][s])==0 and float(steps[1][s])>0 for s in ("lexical","permission","incoming"))
        pieces=list(rows("groups",**key))
        assert [int(s["offset"])for s in pieces]==list(range(0,2304,48))
        def stack(k,n):
            a=g.decode("".join(p[k]for p in pieces))
            assert np.all(a[:,0:2]<=2)and np.all(a[:,2]<=1)and np.all(a[:,3:]<131)
            return a.reshape(2304,n,6)
        answers={k:stack(k,4)for k in g.BRANCH}
        if arm=="renew":assert all(np.array_equal(y,answers["live"])for y in answers.values())
        test=g.panels(stack("target",7),stack("before",3),answers)
        assert len(test)==24
        for z in test:
            same(one("panels",**key,source=z["source"],form=z["form"],branch=z["branch"]),z)
            if z["branch"]=="live":gain[i,arm,z["source"],z["form"]]=z["whole"]
        z=one("reference",**key)
        prior=g.earlier(*(g.decode(z[k],1).ravel()for k in ("target","prior","current")))
        for q in prior:same(one("earlier",**key,part=q["part"],section=q["section"]),q)
        pairs=list(rows("compare",**key))
        assert len(pairs)==7
        matched=all(int(q["flips"])==0 and float(q["logits"])<=1.e-4 for q in pairs)
        assert matched==bool(int(v["gap"]))
        same(one("decision",**key),g.decision(test,prior,matched))
        ctrl=one("controls",**key)
        y,t=[g.decode(ctrl[k])[:,1]for k in ("desired","actual")]
        same(ctrl,dict(n=len(y),speech=int((y==t).sum()),quiet=int(((y==0)&(t!=0)).sum())))
        total+=2304
    for i,arm in seen:
        assert all((i,m)in seen for m in ("carry","renew","bag","gru"))
        if arm!="carry":continue
        assert one("fits",seed=i,arm="renew")["start"]==one("fits",seed=i,arm=arm)["start"]
        for name in g.SOURCES:
            for form in g.FORM:
                a,b=(gain[i,k,name,form]for k in ("carry","renew"))
                same(one("difference",seed=i,source=name,form=form),
                     dict(n=96,carry=a,renew=b,gain=a-b,enough=int(a-b>=10)))
    print("WISHBONE",len(packs),"decks",len(seen),"verified fits",total,"histories",
          sum(int(z["gate"])for z in rows("decision")),"eligible arms")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
