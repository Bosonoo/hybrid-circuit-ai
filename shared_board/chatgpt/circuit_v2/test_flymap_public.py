"""FLYMAP. Independent recount from disclosed answers, task and wiring diagnostics."""
from pathlib import Path
from collections import defaultdict
import re,sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flyfold_public import answer,table,MEASURES

PANELS=("transfer","fresh","double")
NEW=("measured","switch","readdress","return")
OLD=("local","islands","hybrid","slots","tied","gru49")
ALL=OLD+NEW+("sham",)


def assess(t):
    tests=defaultdict(list)
    for r in t["events"]:
        n=r["panel"]
        x=[int(v)for v in r["changes"][1:].split("_")]
        assert r["j"]==len(tests[n])and n in PANELS
        assert len(x)=={"transfer":3,"fresh":24,"double":48}[n]and all(0<=v<30 for v in x)
        tests[n].append(x)
    expected={}
    for n,v in tests.items():
        assert len(v)==256 and len(set(map(tuple,v)))==256
        for u,w in zip(v[::2],v[1::2]):
            assert u[:-3]==w[:-3] and sorted(u[-3:])==sorted(w[-3:])
            assert sum(answer(j,u)!=answer(j,w)for j in range(6))==3
        expected[n]=[answer(j,x)for x in v for j in range(6)]
    if not t["fits"]:return
    assert all(a==b[-24:] for a,b in zip(tests["fresh"],tests["double"],strict=True))
    assert len(set(tuple(x[-3:])for n in ("transfer","fresh")for x in tests[n]))==512
    steps=defaultdict(list)
    for r in t["steps"]:
        steps[r["seed"],r["arm"]].append(r["step"])
        assert all(math.isfinite(float(r[k]))for k in ("loss","norm"))
    fits={}
    for r in t["fits"]:
        i,a=r["seed"],r["arm"]
        assert i in (1,2,3)and a in ALL and (i,a)not in fits
        assert (r["n"],r["width"])==MEASURES.get(a,(346,49))[:2]
        assert all(re.fullmatch("[0-9a-f]{64}",r[k])for k in ("first","last","fit","repeat","course","scripts","evidence"))
        if a in NEW:assert steps.pop((i,a))==list(range(1,513))
        fits[i,a]=r
    assert not steps
    moved={}
    for r in t["wiring"]:
        i,a,d=r["seed"],r["arm"],r["direction"]
        assert a in (*NEW,"sham")and d in (0,1)
        assert (r["edges"],r["n"],r["empty"])==((140,7225,0),(132,7627,0))[d]
        assert 0.<=float(r["lost"])<=1. and float(r["receive"])<1.e-5
        assert 0<=r["overlap"]<=r["edges"]
        moved[i,a,d]=float(r["lost"])
    results={}
    for r in t["outputs"]:
        i,a,n=r["seed"],r["arm"],r["panel"]
        assert (i,a)in fits and n in PANELS and (i,a,n)not in results
        issued=r["answers"]
        assert len(issued)==1536 and set(issued)<=set("abcdefx")
        flags=[("abcdef".find(q)==p)for q,p in zip(issued,expected[n],strict=True)]
        results[i,a,n]=flags,[all(flags[j:j+12])for j in range(0,len(flags),12)]
    for i in (1,2,3):
        if not all((i,a)in fits for a in ALL):continue
        assert len({fits[i,a]["course"]for a in ALL})==1
        s={}
        for a in ALL:
            for n in PANELS:
                x,d=results[i,a,n]
                base=results[i,"measured",n][1]
                gained=sum(p and not q for p,q in zip(base,d))
                spoiled=sum(q and not p for p,q in zip(base,d))
                assert sum(base)-sum(d)==gained-spoiled
                t["panels"].append(dict(seed=i,arm=a,panel=n,right=sum(x),n=len(x),total=len(d),
                         complete=sum(d),measured_repairs=gained,measured_spoils=spoiled))
                s[a,n]=sum(d)
        score=lambda k:s["measured",k]
        gap=lambda names:min(score(n)-s[a,n] for a in names for n in ("fresh","double"))
        weak=any(moved[i,"switch",k]<.15 for k in (0,1))
        sham=max(abs(score(n)-s["sham",n])for n in PANELS)
        reduction=score("transfer")-s["local","transfer"]
        specific=not weak and sham<=2 and gap(NEW[1:])>=12
        good=min(score("fresh"),score("double"))>=96
        extra=gap(("local","islands","hybrid","tied","gru49"))
        t["decision"].append(dict(seed=i,transfer=score("transfer"),fresh=score("fresh"),
                     double=score("double"),short_margin=reduction,moved=int(not weak),
                     structural=gap(NEW[1:]),control=sham,engineering=extra,
                     long_ok=int(good),specific=int(specific),
                     choose=int(specific and good and extra>=12 and reduction>=-2)))


def check():
    t=defaultdict(list)
    for k in ("events","outputs","fits","steps","wiring"):t[k]=list(table("flymap",k))
    assess(t)
    for k in ("panels","decision"):assert t[k]==list(table("flymap",k))
    print("FLYMAP",len(t["fits"]),t["decision"])


if __name__=="__main__":check()
