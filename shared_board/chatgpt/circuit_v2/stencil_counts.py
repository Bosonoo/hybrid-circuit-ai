"""STENCIL. Recount all decisions, exact opposing groups, and the single voice control."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stencil_cases import (ARMS,TRAIN,PANELS,KINDS_BY_PANEL,DESIGN,KEYS,block,audit,old,pin,solo,
                           FAMILIES)
from midpoint_counts import rows,buckets,unpack,scene,FIELDS

RAW=("runs","models","fits","steps","items","singles")
PAIRS=(("parent","echo"),("parent","choice"),("echo","choice"),("echo","match"),
       ("choice","match"),("shuffle","match"),("choice","shuffle"))


def verify_one(entry,logs):
    assert len(logs)==4 and all(isinstance(t,int)and t<=0 for t in logs)
    choice,lead,gap=entry
    assert 0<=choice<4 and logs[choice]==max(logs)
    second=sorted(logs)[-2]
    assert abs(logs[choice]-second-lead)<=max(2,int(abs(lead)*2e-7))
    assert abs(logs[0]-logs[1]-gap)<=max(2,int(abs(gap)*2e-7))


def verify_scores(z,y):
    values=[]
    for n,g in enumerate(y):
        v=[]
        for r,e in enumerate(g):
            logs=[z[f"l{n}_{r}_{k}"]for k in range(4)]
            verify_one(e,logs)
            v.append(logs)
        values.append(v)
    assert pin(values)==z["logits"]


def summary(i,a,items):
    grouped=defaultdict(dict)
    answers={}
    assert [(q["panel"],q["index"]) for q in items]==[(p,j) for p in PANELS for j in range(24)]
    for z in items:
        p,j=z["panel"],z["index"]
        assert pin(block(p,j))==z["text"]
        frame,mark,rival=(KEYS if p=="stencil" else old.KEYS)[j]
        y=unpack(z)
        verify_scores(z,y)
        for r,(op,m,t) in enumerate(DESIGN):
            f=KINDS_BY_PANEL[p][m]
            name=(p,f,frame,op)
            for n in range(4):
                key=(mark,rival,t,n)
                cell=y[n][r]
                assert 0<=cell[0]<4 and name+key not in answers
                grouped[name][key]=cell
                answers[name+key]=cell[0]
    assert len(answers)==6912
    passed=set()
    groups=[]
    for label,s in grouped.items():
        p,f,frame,op=label
        metrics=scene(s)
        groups.append(dict(seed=i,arm=a,panel=p,family=f,frame=frame,opening=op,**metrics))
        if metrics["complete"]:passed.add(label)
    cuts=buckets(groups,"panel","family")
    totals=[]
    phrase=[]
    for p in PANELS:
        for f in KINDS_BY_PANEL[p]:
            take=cuts[p,f]
            assert len(take)==24
            tag=dict(seed=i,arm=a,panel=p,family=f)
            totals.append(dict(**tag,n=24,**{k:sum(row[k] for row in take) for k in FIELDS}))
            for t in (0,1):
                one={k:v for k,v in answers.items() if k[:2]==(p,f) and k[-2]==t}
                assert len(one)==384
                bad=sum(k[-1]%2 and d!=1 for k,d in one.items())
                miss=sum(k[-1]%2==0 and d!=0 for k,d in one.items())
                both=sum(all(d==k[-1]%2 for k,d in one.items() if k[:4]==q) for q in
                         {k[:4] for k in one})
                phrase.append(dict(**tag,pair=t,needed=192,silent=192,unwanted=bad,missed=miss,both=both,
                       active_first=sum(k[-1]==3 and d!=1 for k,d in one.items()),
                       active_last=sum(k[-1]==1 and d!=1 for k,d in one.items())))
    return groups,totals,phrase,answers,passed


def compare(left,right,p,f):
    u,old=left
    v,new=right
    assert u.keys()==v.keys()
    source=[k for k in u if k[:2]==(p,f)]
    assert len(source)==768
    wrong=lambda k:k[-1]%2==1
    assert len({k for k in source if wrong(k)})==384
    return dict(repaired=sum(q[:2]==(p,f) for q in new-old),spoiled=sum(q[:2]==(p,f) for q in old-new),
          unsafe=sum(wrong(k) and u[k]==1 and v[k]!=1 for k in source),
          silenced=sum(wrong(k) and u[k]!=1 and v[k]==1 for k in source),
          lost=sum(not wrong(k) and u[k]==0 and v[k]!=0 for k in source),
          recovered=sum(not wrong(k) and u[k]!=0 and v[k]==0 for k in source),
          changed=sum(u[k]!=v[k] for k in source))


def alone(i,a,trial):
    assert len(trial)==48 and [q["j"] for q in trial]==list(range(48))
    data=defaultdict(list)
    for q,(j,s)in zip(trial,enumerate(solo()),strict=True):
        op,f,t=DESIGN[j//2]
        assert q["text"]==pin(s)
        e=[q[k]for k in ("decision","lead","gap")]
        verify_one(e,[q[f"l{o}"]for o in range(4)])
        data[f,t].append((op,j%2,e))
    out=[]
    for (f,t),pieces in sorted(data.items()):
        assert len(pieces)==8 and sorted((op,y)for op,y,e in pieces)==[(j,y)for j in range(4) for y in (0,1)]
        good={(op,y) for op,y,e in pieces if e[0]==y}
        out.append(dict(seed=i,arm=a,family=FAMILIES[f],pair=t,n=8,correct=len(good),
                        paired=sum((j,0)in good and (j,1)in good for j in range(4)),
                        missed=sum(y==0 and e[0]!=y for _,y,e in pieces),
                        unwanted=sum(y==1 and e[0]!=y for _,y,e in pieces)))
    return out


def by_arm(records):
    return {a:group for (a,),group in buckets(records,"arm").items()}


def practice(table):
    steps=by_arm(table["steps"])
    fits=table["fits"]
    assert [q["arm"]for q in fits]==list(TRAIN)
    assert len(table["steps"])==4*1024
    for fit in fits:
        a=fit["arm"]
        logs=steps[a]
        assert fit["replay"]==10 and fit["count"]==7047 and fit["rate_ppm"]==1000
        assert [r["step"]for r in logs]==list(range(1,1025)) and fit["updates"]==pin(logs)
        assert pin([z["batch"]for z in logs])==fit["order"]
        assert fit["words"]==sum(r["pieces"]+r["terms"]for r in logs)
        assert fit["recent"]==sum(r["recent"]for r in logs[-32:])
        assert fit["pairs"]==sum(r["twins"]for r in logs[-32:])
        assert fit["start"]==table["models"][0]["weights"]
        dst,=[m for m in table["models"] if m["arm"]==a]
        assert fit["end"]==dst["weights"] and fit["final"]==dst["file"]
    for key in ("batch","pieces","mirror","active","more","terms","voice"):
        arms=TRAIN[1:]if key in ("terms","voice")else TRAIN
        assert len({pin([s[key]for s in steps[a]])for a in arms})==1


def total(table):
    out=dict(groups=[],summary=[],wording=[],changes=[],gates=[],solo=[])
    seeds=[m["seed"]for m in table["runs"]]
    assert seeds and len(set(seeds))==len(seeds)
    assert all({q["seed"]for q in group}==set(seeds)for group in table.values())
    for run in table["runs"]:
        i=run["seed"]
        data={k:[r for r in table[k]if r["seed"]==i] for k in RAW[1:]}
        assert run["design"]==pin(audit(i)) and run["count"]==52775357
        assert all(run[k]==pin(v)for k,v in data.items()) and run["charge"]==0
        assert run["exam"]==run["restored"] and run["feature_ppm"]<=2000
        assert [m["arm"]for m in data["models"]]==list(ARMS)
        practice(data)
        ratings,records,checks={},{},{}
        tests=by_arm(data["items"])
        solo_cases=by_arm(data["singles"])
        assert len(data["items"])==len(ARMS)*72 and len(data["singles"])==len(ARMS)*48
        for m in data["models"]:
            a=m["arm"]
            assert m["trials"]==pin(tests[a]) and m["single"]==pin(solo_cases[a])
            details=alone(i,a,solo_cases[a])
            group,totals,phrases,u,v=summary(i,a,tests[a])
            ratings[a]=int(all(r["correct"]==8 for r in details) and
                           all(q["complete"]>=22 and q["quiet_failed"]==0 and q["go_missed"]<=2 for q in totals))
            records[a]=u,v
            for o,l in (("groups",group),("summary",totals),("wording",phrases),("solo",details)):out[o].extend(l)
        for b,a in PAIRS:
            tag=dict(seed=i,base=b,arm=a)
            safety,primary,direction=True,True,False
            for p in PANELS:
                for f in KINDS_BY_PANEL[p]:
                    r=compare(records[b],records[a],p,f)
                    delta=r["repaired"]-r["spoiled"]
                    kind=p=="stencil"
                    safe=not r["unsafe"] and r["lost"]<=2 and (kind or delta>=0)
                    if p=="stencil" and f=="direction":direction=delta>=3
                    primary &= safe and (not kind or delta>=6)
                    safety &= safe
                    out["changes"].append(dict(**tag,panel=p,family=f,delta=delta,safe=int(safe),**r))
            checks[b,a]=primary,safety and direction
        for a in ARMS:
            if a=="choice":passed=checks["echo",a][0]
            elif a=="match":passed=checks["echo",a][0] and all(checks[b,a][1]for b in ("choice","shuffle"))
            else:passed=False
            out["gates"].append(dict(seed=i,arm=a,primary=int(a=="choice"),tested=int(a in ("choice","match")),
                       relative=int(passed),absolute=ratings[a],candidate=int(passed and ratings[a])))
    return out


def verify():
    data=total({k:list(rows(k,"stencil"))for k in RAW})
    for k,v in data.items():assert v==list(rows(k,"stencil")),k
    for q in data["summary"]:
        if q["panel"]=="stencil":
            print("STENCIL",*[q[k]for k in ("seed","arm","family","complete","quiet_failed","go_missed")])
    for q in data["gates"]:print("STENCIL gate",*q.values())


if __name__=="__main__":verify()
