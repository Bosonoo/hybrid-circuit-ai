"""HEADWATER recomputation from anonymised decisions. Standard library only."""
from collections import defaultdict
from pathlib import Path
import math,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from secondpostr_totals import passed

PLANS=("familiar","editor","facts","both","no_gap","long_gap","mirror","cross",
       "north1","north8","south1","south8")
FITS=("hash","flat","slope","gru")
TESTS=("mixed","hold","examiner")+FITS+("flip",)
KEYS=("job","tool","effect")


def state(x,k=""):
    return tuple(x[k+a]for a in KEYS)


def analyze(rows):
    buckets=[rows[j:j+3]for j in range(0,288,3)]
    words=[state(x)for x in rows]
    expected=[state(x,"want")for x in rows]
    other=[state(x,"other")for x in rows]
    hits=[tuple(a==b for a,b in zip(y,z))for y,z in zip(words,expected)]
    correct=[all(s)for s in hits]
    works=[all(correct[j:j+3])for j in range(0,288,3)]
    count=[sum(s)for s in hits]
    complete=ordered=both=0
    for g in buckets:
        assert [x["role"]for x in g]==[0,1,2] and len({x["pair"]for x in g})==1
        u=g[0]
        assert state(u,"want")==state(g[1],"other")==state(g[2],"other")
        assert state(u,"other")==state(g[1],"want")==state(g[2],"want")
        key=u["panel"]
        if key in ("mirror","cross") or key in PLANS[8:]:
            v=g[(2 if u["pair"]>=3 else 1) if key in ("mirror","cross") else 1+u["pair"]%2]
            if u["arm"]=="flat":
                assert u["change"]==v["change"]
            assert state(u,"want")!=state(v,"want")
            complete+=int(state(u)==state(u,"want")and state(v)==state(v,"want"))
            ordered+=int(u["change"]>v["change"])
            both+=int(u["change"]>=500000>v["change"])
    miss=[]
    for role in range(3):
        ids=range(role,288,3)
        bad=N=0
        for j in ids:
            for a,b,x in zip(expected[j],other[j],words[j]):
                N+=a!=b
                bad+=x==b and a!=b
        assert N==192
        miss.append(bad)
    assert all(0<=q[k]<=1000000 for q in rows for k in ("opening","change","side","read"))
    metric=dict(right=sum(count),whole=sum(works),six=complete,ordered=ordered,opposed=both,
        job=sum(h[0]for h in hits),tool=sum(h[1]for h in hits),effect=sum(h[2]for h in hits),
        role0=sum(count[::3]),role1=sum(count[1::3]),role2=sum(count[2::3]),
        revised=192,imagined=192,other=192,stale=miss[0],false=miss[1],leak=miss[2],
        first=sum(y["opening"]>=500000 for y in rows),
        real=sum(y["change"]>=500000 for y in rows[::3]),
        idea=sum(y["change"]>=500000 for y in rows[1::3]),
        outside=sum(y["change"]>=500000 for y in rows[2::3]),
        delay=sum(y["side"]>=500000 for y in rows),question=sum(y["read"]for y in rows))
    assert sum(metric[k]for k in KEYS)==metric["right"]
    return metric,works,[x for y in hits for x in y]


def totals(t):
    by=defaultdict(list)
    for x in t["items"]:by[x["seed"],x["arm"]].append(x)
    assert set(by)=={(v["seed"],v["arm"])for v in t["tests"]}
    for i in (1,2,3):
        seen={}
        for a in TESTS:
            if (i,a)not in by:continue
            allrows=by[i,a]
            assert [z["j"]for z in allrows]==list(range(3456))
            for k,p in enumerate(PLANS):
                cases=allrows[288*k:288*(k+1)]
                assert all(z["panel"]==p for z in cases)
                panel,hits,words=analyze(cases)
                seen[a,p]=(panel,hits,words)
                t["panels"].append(dict(seed=i,arm=a,panel=p,**panel))
        if len(seen)!=len(TESTS)*len(PLANS):continue
        for p in PLANS:
            _,new,words=seen["slope",p]
            for a in TESTS:
                panel,old,prior=seen[a,p]
                out=dict(seed=i,panel=p,versus=a)
                for k,xs,ys in (("group",new,old),("word",words,prior)):
                    out[k+"_won"]=sum(x and not y for x,y in zip(xs,ys))
                    out[k+"_lost"]=sum(y and not x for x,y in zip(xs,ys))
                    assert out[k+"_won"]-out[k+"_lost"]==sum(xs)-sum(ys)
                t["changes"].append(out)
        def value(p,k,ref="slope"):return seen[ref,p][0][k]
        def d(p,k,a):return value(p,k)-value(p,k,a)
        def margin(k):return min(d(p,k,a)for a in ("hash","mixed")for p in ("both","cross"))
        gain,words=map(margin,("whole","right"))
        extra=min(d(p,"whole","hash")for p in PLANS[8:])
        same=d("familiar","whole","mixed")
        kept=d("familiar","right","mixed")
        flips=d("cross","six","flip")
        bad=max(d(p,q,"hash")for p in ("both","cross")for q in ("stale","false","leak"))
        g,w=d("cross","whole","flat"),d("cross","right","flat")
        goal=gain>=8 and words>=30 and g>=4 and w>=20 and flips>=4 and extra>=0 and same>=-2 and kept>=-17 and bad<=2
        base={(r["arm"],r["panel"]):r for r in table("secondpostr","panels")if r["seed"]==i}
        scores={p:int(passed(seen["slope",p][0],base["temporary",p],seen["hold",p][0]))for p in
                       ("familiar","both","mirror","cross")}
        limit=value("no_gap","right")-value("long_gap","right")
        retains=100*(value("familiar","right")-base["delayed","familiar"]["right"])>=-2*864
        improve=min(value(p,"right")-base["delayed",p]["right"]for p in ("both","cross"))
        strict=all(scores.values()) and limit*100<=3*864 and retains and improve>=100
        gru=min(d(p,"whole","gru")for p in ("both","cross"))
        t["decision"].append(dict(seed=i,groups=gain,words=words,flat_groups=g,flat_words=w,
            flipped=flips,extra=extra,earlier=same,retained=kept,harm=bad,narrow=int(goal),
            **scores,drop=limit,old=int(retains),lift=improve,strict=int(strict),gru=gru,propose=int(strict and goal),
            unique=int(strict and goal and gru>=8)))


def check():
    assert not sys.flags.optimize
    read=lambda k:list(table("headwater",k))
    t=defaultdict(list)
    for k in ("settings","tests","items","fits","updates"):t[k]=read(k)
    settings={z["seed"]:z for z in t["settings"]}
    assert len(settings)==len(t["settings"])
    for i,v in settings.items():
        assert i in (1,2,3)and (v["size"],v["steps"],v["batch"],v["count"])==(220,1080,32,3456)
        assert v["data"]=="3d8b904680ca731eeed2a7018c34c70a01968ab54373f8cf90b52842957f02b2"
    prior={(x["seed"],x["arm"]):x for x in table("secondpostr","tests") if x["arm"]in TESTS[:3]}
    fits={(z["seed"],z["kind"]):z for z in t["fits"]}
    history=defaultdict(list)
    for v in t["updates"]:
        key=v["seed"],v["kind"]
        assert v["k"]==1+len(history[key]) and math.isfinite(float(v["loss"])+float(v["norm"]))
        history[key].append(v["batch"])
    assert len(fits)==len(t["fits"])and set(history)==set(fits)
    for (i,a),v in fits.items():
        assert v["cfg"]==settings[i]["receipt"] and v["first"]!=v["final"]
        assert v["count"]==(4657 if a=="gru"else 4627) and re.fullmatch("[a-f0-9]{64}",v["restart"])
        assert len(history[i,a])==1080 and history[i,"hash"]==history[i,a]
        if a!="gru":assert v["first"]==fits[i,"hash"]["first"]
    for r in t["tests"]:
        i,a=r["seed"],r["arm"]
        assert r["cfg"]==settings[i]["receipt"] and r["exam"]!=r["replay"]
        if a in TESTS[:3]:
            z=prior[i,a]
            assert z["exam"]==r["prior"]and z["verified"] and z["model"]==r["model"]
        else:assert r["model"]==fits[i,"slope"if a=="flip"else a]["receipt"]
    old={(z["seed"],z["arm"],z["j"]):z for z in table("secondpostr","words")if z["arm"]in TESTS[:3]}
    for z in t["items"]:
        if z["arm"]in TESTS[:3]and z["j"]<2304:
            ref=old[z["seed"],z["arm"],z["j"]]
            assert ref["record"]==z["answers"] and state(z)==state(ref)
    totals(t)
    for k in ("panels","changes","decision"):assert t[k]==read(k),k
    print("HEADWATER",len(fits),len(t["tests"]),len(t["items"]),t["decision"])


if __name__=="__main__":check()
