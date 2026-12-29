"""BARTER. Recompute free answer scores with all experimental apparatus removed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_exam as exam
from barter_cases import ARMS,STEPS,pin
from loom_counts import buckets,rows
from worksheet_counts import changes,tidy,outcome

BASE="balanced"
RAW=("origin","visits","items","learning","steps")
TARGET="a380fb2ad0fa0283c8716122d3f8d32f83d9669d8dca024c22ac6888a1f04af2"
ACT=("silent",*exam.KEYS)
JOINT=("silent","roles","operands","counts","complete")
KEYS=("panel","j","first","voice","rev")
PARTS=("silent","detail","answer","extra","prior")


def grade(u,records):
    given={r["kind"]:r for r in records}
    assert tuple(given)==ACT and len(records)==len(ACT)
    memory=given["silent"]["after"]
    for kind,q,v in zip(ACT,u["questions"],u["answers"],strict=True):
        r=given[kind]
        assert r["request"]==pin(q)and r["target"]==pin(tidy(v))
        assert r["ok"]==outcome(r)and 1<=r["pieces"]<=32
        assert r["before"]==("none"if kind=="silent"else memory)
        assert 0<=r["bad"]<=r["pieces"]
        assert all(r[k]in (0,1)for k in ("raw","ended","sent","ok"))
    ok={k:r["ok"]for k,r in given.items()}
    both=lambda a,b:ok[a]*ok[b]
    same=lambda a,b:int(given[a]["symbol"]==given[b]["symbol"])
    figures=both("start","amount")
    people=both("giver","receiver")
    final=both("left","right")
    opposite=sum(int(given[a]["symbol"]==given[b]["target"])for a,b in (("left","right"),("right","left")))
    expressed=sum(y["sent"]for k,y in given.items()if k!="silent")
    return dict(**ok,roles=people,operands=figures,counts=final,complete=int(all(ok.values())),
            role_count=people*final,operand_count=figures*final,ready=people*figures,
            role_and_operand_count=people*figures*final,opposite=opposite,
            same_role=same("giver","receiver"),same_amount=same("left","right"),
            raw=given["silent"]["raw"],spoken=expressed,latequiet=6-expressed,
            live=sum(given[k]["sent"]<<idx for idx,k in enumerate(ACT[1:])),
            bad=sum(r["bad"]for r in records),truncated=sum(1-r["ended"]for r in records))


def one_arm(model,visits,items):
    assert model["deck"]==TARGET and len(visits)==192 and len(items)==1344
    assert model["visits"]==pin(visits) and model["items"]==pin(items)
    assert pin({"/".join(str(q[k])for k in KEYS):q["exam"]for q in visits})==model["repeat"]==model["exam"]
    tag={k:model[k]for k in ("seed","arm")}
    answers=buckets(items,*KEYS)
    assert len(answers)==192
    cases=[]
    labels=[]
    for v,u in zip(visits,exam.all_cases(),strict=True):
        k=exam.key(u)
        assert k==tuple(v[key]for key in KEYS)and pin(u)==v["case"]
        assert v["exam"]==v["repeat"] and pin(answers[k])==v["items"]
        assert v["author"]==model["author"]
        values=grade(u,answers[k])
        cases.append(dict(**tag,**dict(zip(KEYS,k,strict=True)),**values))
        labels.append({y["kind"]:y for y in answers[k]})
    pairs=[]
    for j in range(0,192,2):
        a,b=cases[j:j+2]
        assert a["rev"]==0 and b["rev"]==1
        assert all(a[k]==b[k]for k in KEYS[:-1])
        checks={k:a[k]*b[k]for k in (*JOINT,*exam.KEYS,"ready")}
        for item in ("left","right","giver","receiver"):
            x,y=[v[item]for v in labels[j:j+2]]
            assert x["target"]!=y["target"]
            for key,src in (("same","symbol"),("rawsame","base"),("samefirst","initial")):
                checks[f"{key}_{item}"]=int(x[src]==y[src])
        pairs.append(dict(**tag,**{k:a[k]for k in KEYS[:-1]},**checks))
    totals=[]
    for p in exam.NAMESPACES:
        for f,v in ((-1,-1),(0,0),(1,0),(0,1),(1,1)):
            def select(data):
                return [x for x in data if x["panel"]==p and (f==-1 or (x["first"],x["voice"])==(f,v))]
            part,twins=select(cases),select(pairs)
            assert len(part)==2*len(twins)==(96 if f==-1 else 24)
            total={k:sum(y[k]for y in part)for k in values if k!="live"}
            group={"pair_"+k:sum(q[k]for q in twins)for k in checks}
            totals.append(dict(**tag,panel=p,first=f,voice=v,n=len(part),**total,**group))
    return cases,pairs,totals


def training(model,meta,steps):
    assert len(steps)==STEPS and meta["steps"]==pin(steps)
    assert meta["parent"]==model["parent"] and meta["model"]==model["author"]
    assert meta["warm"]<86 and meta["peak"]<6.5*2**30 and meta["replay"]==10
    assert meta["total"]==52775357 and meta["tuned"]==1105920
    assert meta["extra"]=={"aux":2564,"swap":2560}.get(model["arm"],0)
    assert meta["final"]==model["pack"] and meta["steps"] and meta["calibration"]>=4
    for j,s in enumerate(steps,1):
        assert s["step"]==j and s["silent"]==4
        assert sum(s[k]for k in PARTS)==s["pieces"]
        assert sum(s["hit_"+k]for k in PARTS)==s["correct"]
        assert all(0<=s["hit_"+k]<=s[k]for k in PARTS)
        assert s["starts"]>36 and s["live"]<=s["ticks"]
    intervals=((1,32),(33,100),(101,160),(161,320),(321,480),(481,608),(609,640),(1,640))
    for lo,hi in intervals:
        total={k:sum(y[k]for y in steps[lo-1:hi])for k in
              ("pieces","correct","ticks","live","raw","sources","starts","began",*PARTS,*["hit_"+k for k in PARTS])}
        yield dict(seed=model["seed"],arm=model["arm"],lo=lo,hi=hi,**total)


def compare(i,ref,new,prior,later):
    assert len(prior)==len(later)==96
    assert all(tuple(u[k]for k in KEYS[:-1])==tuple(v[k]for k in KEYS[:-1])for u,v in zip(prior,later,strict=True))
    for p in exam.NAMESPACES:
        x,y=([r for r in group if r["panel"]==p]for group in (prior,later))
        assert len(x)==len(y)==48
        for k in JOINT:
            yield dict(seed=i,baseline=ref,arm=new,panel=p,**changes(x,y,k))


def gate(i,records,all_cases):
    names={k[1]for k in all_cases if k[0]==i}
    if BASE not in names:return
    entries={(v["baseline"],v["arm"],v["panel"],v["measure"]):v for v in records if v["seed"]==i}
    for a in ARMS:
        if a not in names:continue
        old=all_cases[i,BASE]
        now=all_cases[i,a]
        refused=sum((y["live"]&~x["live"]).bit_count()for x,y in zip(now,old,strict=True))
        bad=sum(q["bad"]for q in now)
        safety=sum(1-q["silent"]for q in now)
        def delta(b,m="counts",p="recast",n="net"):return entries[b,a,p,m][n]
        prior=int(all(delta(BASE,k,p)>=0 for p in exam.NAMESPACES for k in ("roles","operands")))
        valid=int(not safety and not bad and not refused)
        fork=swap=-1
        if a=="fork"and "serial"in names:
            fork=int(delta("serial")>=6 and delta("serial",n="spoils")<=2 and delta("serial",p="familiar")>0)
        if a=="swap" and all(z in names for z in ("fork","random","aux")):
            swap=int(delta("fork","complete")>=3 and all(delta(b)>=6 and delta(b,p="familiar")>=4 and
                     delta(b,n="spoils")<=2 for b in ("fork","random","aux")))
        yield dict(seed=i,arm=a,net=delta(BASE),lost=delta(BASE,n="spoils"),silent_loss=refused,bad=bad,
             quiet_lost=safety,valid=valid,retained=prior,fork=fork,swap=swap,
             signal=int(prior and valid and max(fork,swap)==1))


def aggregate(origin,visits,items,learning,steps):
    assert exam.audit()==TARGET
    source=list(rows("origins","worksheet"))
    parents={(r["seed"],r["arm"]):r for r in source}
    models,v,r,meta,logs=(buckets(x,"seed","arm")for x in (origin,visits,items,learning,steps))
    assert models and set(models)==set(v)==set(r)
    assert {k for k in models if k[1]!=BASE}==set(meta)==set(logs)
    full={};twins={}
    output={k:[]for k in ("panels","cases","pairs","curves","changes","decision")}
    tracked={}
    for key in models:
        (m,)=models[key]
        i,a=key
        assert i in (1,2,3)and a in (BASE,*ARMS)
        parent=parents[i,BASE]
        if a==BASE:
            assert parent["author"]==m["author"] and m["pack"]==parent["model"]
        else:
            assert parent["author"]==m["parent"] and m["author"]!=m["parent"]
            (z,)=meta[key]
            common=pin([z["basis"],z["parent"],z["cache"],z["course"],
                       [[u[k]for k in ("sample","live","pieces","starts",*PARTS)]for u in logs[key]]])
            assert tracked.setdefault(i,common)==common
            output["curves"].extend(training(m,z,logs[key]))
        s,p,summary=one_arm(m,v[key],r[key])
        full[key],twins[key]=s,p
        output["cases"].extend(s)
        output["pairs"].extend(p)
        output["panels"].extend(summary)
    for (i,a),data in twins.items():
        for (j,b),prior in twins.items():
            if i==j and b!=a and (b==BASE or a in ("fork","swap")):
                output["changes"].extend(compare(i,b,a,prior,data))
    for i in sorted({k[0]for k in full}):output["decision"].extend(gate(i,output["changes"],full))
    return output


def verify():
    records=aggregate(**{k:list(rows(k,"barter"))for k in RAW})
    for k,values in records.items():assert list(rows(k,"barter"))==values,k
    for s in records["panels"]:
        if s["first"]==-1:
            print("BARTER",*[s[k]for k in ("seed","arm","panel","operands","roles","counts","pair_counts","pair_complete","bad")])
    return records


if __name__=="__main__":verify()
