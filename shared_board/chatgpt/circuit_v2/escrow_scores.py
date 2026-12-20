"""Rebuild public controls and unassisted counts without publishing any answers."""
from collections import defaultdict
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from crosswire_scores import load,body,outcome
from hinge_cases import score as grade
from escrow_cases import exam,sessions,inputs,KEYS,DECKS,TRIALS,ARMS,VISIT,course,lock
from escrow_train import digest,signature,config,folder as training
from escrow_run import dossier,prior,reference,select,CONTEXTS,LABELS,STUDY,MAXIMUM

have=lambda p:(report.DATA/p).is_file()


def review(t,base,proof,pool):
    arm,i=base.values()
    f=training(Path("."),arm,i)
    if not have(f/"settings.json"):
        return
    cfg=report.read(f/"settings.json")
    before=report.read(Path("v2hingeoriginal"+arm+str(i))/"settings.json")
    assert cfg==config(arm,i,before["origin"],pool,proof)
    keys="n stimuli voltages setting lr extra extra_values threshold steps clip batch betas early optimizer lock prior pool"
    t["settings"].append(dict(**base,**report.subset(cfg,keys),fit=signature(cfg),count=cfg["base"]["count"],
        parent=cfg["base"]["sha256"],practice=proof["practice"],held=proof["held"],distinct=proof["distinct"],
        omitted=proof["rejected"],overlap=proof["overlap"],names=proof["excluded_names"],**proof["pairs"],**cfg["programs"]))
    if not have(f/"result.json"):
        return
    fit=report.read(f/"result.json")
    assert fit["weight"]==digest(report.DATA/f/"license.f32")
    assert fit["config"]==signature(cfg) and fit["reproduced"]==10
    history=fit["updates"]
    assert len(history)==cfg["steps"]
    for j,row in enumerate(history,1):
        assert j==row["step"] and math.isfinite(row["norm"]) and math.isfinite(row["loss"])
        t["updates"].append(dict(**base,**report.subset(row,"step loss norm correct early")))
    t["fits"].append(dict(**base,**report.subset(fit,"config weight reproduced seconds"),
          first=history[0]["loss"],last=history[-1]["loss"],examples=cfg["steps"]*cfg["batch"]))
    return cfg,fit


def gates(t,meta,values,view,offset=0):
    ready={}
    for key,pair in values.items():
        if key=="prefix":
            continue
        wanted=int(key in LABELS)
        active=select(view,key,values)
        ready[key]=[int(z==wanted) for z in active]
        assert all(math.isfinite(z) for row in pair.values() for z in row)
        t["permissions"].append(dict(**meta,view=view,message=key,offset=offset,expected=wanted,
            allow=sum(active),correct=sum(ready[key]),denominator=12,
            final=sum(pair["final"])/12,early=sum(pair["early"])/12,low=min(pair["final"]),high=max(pair["final"])))
    return ready


def check(t,meta,doc,pool,code,mask):
    deck,k=meta["deck"],meta["role"]
    facts=inputs(pool,deck,k)
    assert set(doc["signals"])==set(exam(pool,deck,k))
    assert set(doc["answers"])==set(ARMS)
    counts={}
    for view in ARMS:
        ready=gates(t,meta,doc["signals"],view)
        parts={}
        for task,answers in doc["answers"][view].items():
            trials=[]
            for j,(reply,record) in enumerate(zip(answers,facts,strict=True)):
                a,b=record["expected"],facts[j^1]["expected"]
                if task.endswith("_apply"):
                    a,b=b,a
                z=outcome(reply,a,b,code,mask)
                t["speech"].append(dict(**meta,view=view,task=task,number=j,**z))
                trials.append(z)
            assert len(trials)==12
            parts[task]=trials
        if view=="native":
            base=parts
        old=base["q0"]+base["q1"]
        now=parts["q0"]+parts["q1"]
        p=dict(**meta,view=view,questions=24,
            **{k:sum(r[k] for r in now) for k in ("correct","opposite","surface","spelling","ended")},
            pairs=sum(x["correct"]*y["correct"] for x,y in zip(now[::2],now[1::2],strict=True)),
            lost=sum(x["correct"]*(1-y["correct"]) for x,y in zip(old,now,strict=True)),
            gained=sum((1-x["correct"])*y["correct"] for x,y in zip(old,now,strict=True)))
        t["recall"].append(p)
        edits={}
        for mode in CONTEXTS:
            a,b=parts[mode+"_apply"],parts[mode+"_leave"]
            x=base[mode+"_apply"]
            l,r=("yes","no") if mode=="late" else ("apply","leave")
            both=sum(u["correct"]*v["correct"] for u,v in zip(a,b,strict=True))
            e=dict(**meta,view=view,mode=mode,denominator=12,changed=sum(z["correct"] for z in a),
                   kept=sum(z["correct"] for z in b),adopted=sum(z["opposite"] for z in b),
                   lost=sum(u["correct"]*(1-v["correct"]) for u,v in zip(x,a,strict=True)),both=both,
                   decisions=sum(u*v for u,v in zip(ready[l],ready[r],strict=True)))
            t["edits"].append(e)
            edits[mode]=e
        counts[view]=p,edits
    return counts


def conversation(t,base,record,code,mask):
    assert len(record["signals"])==4 and set(record["answers"])==set(VISIT)
    sizes={}
    for view in VISIT:
        for i,voltages in enumerate(record["signals"]):
            gates(t,dict(**base,deck="natural",role="all"),voltages,view,i*12)
        data=[]
        for d,v in zip(sessions("natural"),record["answers"][view],strict=True):
            for x in [v["open"],*v["apply"],*v["leave"]]:
                assert x["reason"] in ("end","limit") and (x["reason"]=="limit")== (len(x["ids"])==MAXIMUM)
                assert x["text"]==code.decode(x["ids"]) and len(x["ids"])<=MAXIMUM
                assert all(i>=8 and mask[i] for i in x["ids"])
            y=grade(d,"natural",v)
            data.append(y)
            t["visits"].append(dict(**base,view=view,**y))
        for who in (-1,0,1,2):
            rows=[z for z in data if who<0 or z["role"]==who]
            assert len(rows)==(48 if who==-1 else 16)
            fields="initial apply leave apply_ok leave_ok apply_same leave_same apply_opposite leave_opposite both complete strict"
            p=dict(**base,view=view,role=who,total=len(rows),**{k:sum(r[k] for r in rows) for k in fields.split()})
            t["natural"].append(p)
            if who<0:
                sizes[view]=p
    return sizes


def decision(data,extra):
    gains=[]
    lost=[]
    opposite=[]
    real=[]
    heard=[]
    effect=[]
    everything=[]
    for (deck,key),entry in data.items():
        p,c=entry["final"]
        old=entry["native"][0]
        lost.append(p["lost"])
        opposite.append(p["opposite"]-old["opposite"])
        if key=="name":
            gains.append(p["correct"]-old["correct"])
            if deck=="original":
                real.extend(c[k]["lost"] for k in ("clear","delayed"))
        heard.append(c["late"]["decisions"])
        effect.append(c["late"]["both"]-entry["early"][1]["late"]["both"])
        everything.append(p["correct"]>=18 and p["pairs"]>=8 and min(r["both"] for r in c.values())>=9)
    assert len(data)==6 and len(real)==2 and len(gains)==2
    meets=int(min(gains)>=4 and max(lost)<=2 and max(opposite)<=1 and max(real)<=2
               and min(heard)>=10 and min(effect)>=3)
    h=extra["final"]["complete"]
    return dict(name_gain=min(gains),loss=max(lost),extra_opposite=max(opposite),lost_edit=max(real),
            decisions=min(heard),late=min(effect),narrow=meets,natural=h,
            full=int(all(everything) and h>=36),all_gates=int(meets and all(everything) and h>=36))


def one(t,arm,i,proof,pool,code,mask):
    base=dict(arm=arm,seed=i)
    ready=review(t,base,proof,pool)
    f=Path("v2escrow"+arm+str(i))
    if ready is None or not have(f/"settings.json"):
        return
    cfg,fit=ready
    setup=report.read(f/"settings.json")
    assert setup==dossier(cfg,fit)
    data={}
    hashes={}
    for name in [d+"_"+k for d in DECKS for k in KEYS]+["natural"]:
        p=f/(name+".json")
        if not have(p):
            continue
        hashes[name]=digest(report.DATA/p)
        r=report.read(p)
        assert r["panel"]==name and r["settings"]==signature(setup)
        ref=prior(report.DATA,name,cfg)
        assert r["reference"]==signature(ref)
        doc=body(f/(name+".private"),r["source"])
        reference(doc,ref,cfg["n"])
        t["receipts"].append(dict(**base,**report.subset(r,"panel reference settings source seconds shared"),runner=setup["test"]))
        if name=="natural":
            extra=conversation(t,base,doc,code,mask)
        else:
            deck,key=name.split("_")
            data[deck,key]=check(t,dict(**base,deck=deck,role=key),doc,pool,code,mask)
    if have(f/"complete.json"):
        assert len(hashes)==7 and hashes==report.read(f/"complete.json")
        t["decisions"].append(dict(**base,**decision(data,extra)))


def emit():
    data,code,mask=load()
    pool=data["pool"]
    assert lock(pool)==STUDY
    t=defaultdict(list)
    for i in (1,2,3):
        if not any(have(training(Path("."),a,i)/"settings.json") for a in TRIALS):
            continue
        _,proof=course(pool,i)
        for arm in TRIALS:
            one(t,arm,i,proof,pool,code,mask)
    print("ESCROW",len(t["fits"]),len(t["receipts"]),len(t["decisions"]))
    for k,rows in t.items():
        if k in ("updates","speech","permissions"):
            for j in range(0,len(rows),3200):
                report.output("escrow_"+k+"_"+str(1+j//3200).zfill(2)+".csv",rows[j:j+3200])
        elif rows:
            report.output("escrow_"+k+".csv",rows)


if __name__=="__main__":
    emit()
