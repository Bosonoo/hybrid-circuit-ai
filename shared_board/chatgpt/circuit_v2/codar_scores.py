"""CODAR. The same optical receipts, a new length and the previous control on it."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from coda_scores import (fetch,ROOT,location as original_folder,load,task,old,motor,OLD,previous,
                         training,condition as earlier)
from codar_fit import location,SEAL,ARMS,MODELS,sig,digest
from codar_cases import material,COUNTS
from codar_run import configuration

POSITIVE=("start","direct","interrupt","correct","chat","effect")


def confirmed(t,p,meta,proof,cfg,n):
    result=p/"result.json"
    if not result.exists() or not (p/"restart.json").exists():
        return False
    full=fetch(result)
    assert full==dict(settings=sig(cfg),proof=proof)
    d=fetch(p/"restart.json")
    assert d["result"]==digest(result) and d["settings"]==sig(cfg)
    q=d["proof"]
    assert len(q)==n and all(v["turn"]==proof[k] for k,v in q.items())
    facts={k:sum(u[k] for u in q.values()) for k in ("restored","repeated","ticks")}
    t["restart"].append(dict(**meta,**facts,result=digest(result)))
    return True


def reference(t,arm,i,lesson,tests,old_cases):
    h=original_folder(ROOT,arm,i)
    desk=location(ROOT,arm,i)/lesson/"legacy"
    if not (desk/"settings.json").exists():
        return
    base=fetch(h/"settings.json")
    fit=fetch(h/lesson/"result.json")
    assert fit["trained"]==digest(h/lesson/"parameters.f32")
    assert fit["setup"]==sig([base,lesson])
    cfg=fetch(desk/"settings.json")
    assert cfg==configuration(base,fit,lesson,True)
    proof={}
    meta=dict(arm=arm,seed=i,lesson=lesson,relative=0)
    extra=task(t,meta,desk,cfg,"five",tests["five"],proof)
    if not extra or not confirmed(t,desk,meta,proof,cfg,12):
        return
    records=defaultdict(list)
    prior={k:tests[k] for k in ("held","length")}
    info=earlier(records,arm,i,lesson,prior,old_cases)
    if not info:
        return
    panels={r["panel"]:r for r in records["totals"]}
    panels.update(five=extra)
    return panels


def condition(t,arm,i,lesson,tests,old_cases):
    loc=location(ROOT,arm,i)
    p=loc/lesson
    meta=dict(arm=arm,seed=i,lesson=lesson,relative=1)
    if not (loc/"settings.json").exists():
        return
    base=fetch(loc/"settings.json")
    assert base["seal"]==SEAL and base["arm"]==arm and base["seed"]==i
    h=original_folder(ROOT,arm,i)
    assert base["control"]==sig(fetch(h/"settings.json"))
    if (loc/"course.json").exists():
        assert fetch(loc/"course.json")==fetch(h/"course.json")
    fit=training(t,meta,p,base)
    p=p/"desk"
    if not fit or not (p/"settings.json").exists():
        return
    cfg=fetch(p/"settings.json")
    assert cfg==configuration(base,fit,lesson)
    proof={}
    panels={s:task(t,meta,p,cfg,s,rows,proof) for s,rows in tests.items()}
    baseline=previous(ROOT,arm,i)/"desk"/"familiar"
    earlier=[]
    for j,r in enumerate(old_cases):
        res=load(p/"earlier","old%02d"%j,cfg)
        if not res:
            continue
        d,_,key=res
        proof["old"+str(j)]=key
        motor(t,dict(**meta,panel="old",case=j),d,key)
        scores=old(d["entries"],r)
        past=baseline/("set%02d.json"%(j//2))
        if past.is_file():
            original=old(fetch(past)["steps"][j%2],r)
            scores.update({"was_"+k:v for k,v in original.items()})
            scores.update({"lost_"+k:int(v>scores[k]) for k,v in original.items()})
            earlier.append(scores)
        t["old"].append(dict(**meta,case=j,**scores))
    if len(earlier)!=24 or not all(panels.values()):
        return
    if not confirmed(t,p,meta,proof,cfg,sum(COUNTS.values())):
        return
    lost={"lost_"+k:sum(x["lost_"+k] for x in earlier) for k in OLD}
    return panels,lost


def decision(current,old,control,lost):
    h,f,g=(current[k] for k in COUNTS)
    x,y,z=(old[k] for k in COUNTS)
    delta=f["start"]-y["start"]
    extra=g["start"]-z["start"]
    net=h["start"]-x["start"]
    mechanism=int(delta>=6 and extra>=4 and net>=-2 and min(f["interrupt"],g["interrupt"])>=4)
    effect=h["effect"]-control["held"]["effect"]
    accepted=int(h["start"]>=20 and h["effect"]>=16 and min(h[k] for k in
                   ("direct","interrupt","correct","chat"))>=18 and effect>=4)
    safe=int(not any(q["unsafe"] or q["stuck"] for q in (h,f,g)))
    kept=int(max(lost.values())<=2)
    longer=int(min(q[k] for k in POSITIVE for q in (f,g))>=9)
    good=mechanism*accepted*safe*kept*longer
    return dict(held_change=net,four_change=delta,five_change=extra,**lost,gain=effect,
       held=accepted,safer=safe,kept=kept,transfer=longer,boundary=mechanism,passed=good,
       expected=int(f["start"]>=5 and g["start"]>=3 and f["effect"]+g["effect"]>0
                    and max(lost.values())>0 and not good))


def emit():
    tests,_,prior,stamp=material(ROOT)
    assert sig(stamp)==SEAL
    t=defaultdict(list)
    for i in (1,2,3):
        for arm in MODELS:
            old=[reference(t,arm,i,x,tests,prior) for x in ARMS]
            a,b=(condition(t,arm,i,x,tests,prior) for x in ARMS)
            if all(old) and a and b:
                t["decisions"].append(dict(arm=arm,seed=i,**decision(a[0],old[0],b[0],a[1])))
    print("CODAR",len(t["fits"]),len(t["visits"]),len(t["restart"]),len(t["decisions"]))
    for name,rows in t.items():
        chunk={"steps":2000,"motor":1500,"forecast":1800,"visits":1300,"gradients":4500}.get(name,4000)
        for j in range(0,len(rows),chunk):
            stem="codar_"+name+("_%02d"%(1+j//chunk) if chunk<4000 else "")
            report.output(stem+".csv",rows[j:j+chunk])


if __name__=="__main__":
    emit()
