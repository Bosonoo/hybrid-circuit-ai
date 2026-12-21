"""AFTERIMAGE. Isolated reach, archived failures and physical consequences."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from afterimage_run import (config,folder,planned,MODES,PARENTS,ACTIVE,PROBES,QUIET_N,
                 digest,sig,trace,read,verified,MOTION)
from afterimage_desk import plan,MODELS,STYLES,SIZE,location
from absence_fit import receipt
import notepad_scores as exam
import report
ROOT=report.DATA


def isolated(before,after):
    assert len(before)==len(after)==ACTIVE+PROBES+QUIET_N
    assert all(x["visible"]==y["visible"] and x["index"]==y["index"]==j
               for j,(x,y) in enumerate(zip(before,after,strict=True)))
    assert all(y["checked"]==y["ticks"]-y["fork"] and y["checked"]>=1
               for y in after if y["recovered"])
    assert all(x["motion"]==y["motion"] for x,y in zip(before,after) if y["fork"]<0 and not y["blocked"])
    assert all(z["ticks"]<=MOTION and z["applied"]+z["blocked"]==z["attempted"] for z in before+after)
    def good(x):
        return bool(x["right"] and not x["wrong"] and not x["blocked"])
    repaired=sum(not good(x) and good(y) for x,y in zip(before,after))
    harmed=sum(good(x) and not good(y) for x,y in zip(before,after))
    noise=sum(q["wrong"] or q["denied"] or q["blocked"] or q["held"] for q in after)
    new=sum(any(y[k]>x[k] for k in ("wrong","denied","blocked","held")) for x,y in zip(before,after))
    return dict(ordinary=sum(map(good,before)),correct=sum(map(good,after)),repairs=repaired,
           spoilt=harmed,net=repaired-harmed,violations=noise,additional=new,
           foreseen=int(repaired-harmed>=4 and not new),
           passed=int(sum(map(good,after))>=68 and not noise))


def summarize(t,arm,i):
    where=folder(ROOT,arm,i)
    who=dict(arm=arm,seed=i)
    if arm in PARENTS and (where/"settings.json").exists():
        setup=exam.pull(where/"settings.json")
        assert setup==config(arm,i)
        t["isolation"].append(dict(**{k:v for k,v in setup.items() if k!="code"},**setup["code"]))
    if arm in PARENTS and (where/"isolated.json").exists():
        raw=exam.pull(where/"isolated.json")
        assert raw["config"]==sig(setup)
        r=raw["rows"]
        a,b=r[::2],r[1::2]
        for j,world in enumerate(planned()):
            for ix,row in enumerate((a[j],b[j])):
                assert row["expected"]==world["expected"] and row["kind"]==world["kind"]
                assert row["enabled"]==ix
                t["attempts_single"].append(dict(**who,**row))
        t["selection"].append(dict(**who,hand=raw["hand"],seconds=raw["seconds"],**isolated(a,b)))
        for label,data in zip(MODES,(a,b)):
            for k in sorted({x["kind"] for x in data}):
                q=[x for x in data if x["kind"]==k]
                t["movements"].append(dict(**who,mode=label,kind=k,n=len(q),
                     **{col:sum(x[col] for x in q) for col in ("attempted","applied","missing","explained",
                           "recovered","blocked","held","wrong","denied","miss","clean","right","ticks","checked")}))
        if (where/"audit.json").exists():
            old=exam.pull(where/"audit.json")
            assert old["source"]==digest(where/"isolated.json")
            for row in old["details"]:
                t["earlier"].append(dict(**who,**row))
            for stage in STYLES:
                g=[x for x in old["details"] if x["stage"]==stage and x["choice"]==0 and x["pressed"]==0]
                t["audit"].append(dict(**who,stage=stage,before_press=len(g),
                         optical=sum(x["problem"] for x in g),due=sum(x["explained"] for x in g),
                         held=sum(x["filled"] for x in g)))


def compare_full(t,meta,base,after):
    # The denominator is always the whole task. Count newly reached
    # interactions separately. The same earlier history can give rise to
    # more than one later visit once a failed menu becomes reachable.
    access=lambda r:bool(r and r["entry"])
    score=lambda r:bool(r and r["right"])
    a={(x["example"],x["step"]):x for x in base}
    b={(x["example"],x["step"]):x for x in after}
    assert len(a)==len(base) and len(b)==len(after)
    gains=lost=absolute=held=0
    for k in sorted(set(a)|set(b)):
        x,y=a.get(k),b.get(k)
        menu=k[1] not in exam.PAUSE
        gold=access(x) and menu
        new=access(y) and menu
        gains+=int(new and not gold)
        lost+=int(gold and not new)
        if y:
            absolute+=int(y["closed"]==7)
            held+=y["unreleased"]
        t["paired"].append(dict(**meta,example=k[0],step=k[1],before=int(bool(x)),after=int(bool(y)),
              old=int(gold),new=int(new),first=int(score(x)),second=int(score(y)),
              old_stop=x["closed"] if x else -1,new_stop=y["closed"] if y else -1))
    return dict(added=gains,dropped=lost,net=gains-lost,blocked=absolute,held=held)


def physical(t,arm,i,tests):
    out=folder(ROOT,arm,i)/"desk"
    if not (out/"settings.json").exists():
        return
    base=location(ROOT,arm,i)
    old=base/"label"/"desk"
    assert (old/"restart.json").is_file()
    cfg=read(base/"settings.json")
    fit=receipt(base,cfg,"label")
    target=dict(arm=arm,seed=i,lesson="label")
    done={}
    start=len(t["attempts"])
    exam.grade_one(t,target,cfg,fit,tests,done,out,plan)
    items=t["attempts"][start:]
    if not done:
        return
    base_rows=defaultdict(list)
    prior={}
    from absence_continue import plan as fixed
    exam.grade_one(base_rows,target,cfg,fit,tests,prior,old,fixed)
    for (stage,lesson),after in done.items():
        before=prior[stage,lesson]
        assert digest(out/stage/"teacher.private")==digest(old/stage/"teacher.private")
        key=dict(arm=arm,seed=i,stage=stage)
        sub=lambda rows:[x for x in rows if x["stage"]==stage]
        direct=compare_full(t,key,sub(base_rows["attempts"]),sub(items))
        more={k:after[k]-before[k] for k in ("complete","recipient","write","own","other","blank",
                                 "renewed","forbidden","violation","unsafe","wrong","bad_menu","plain")}
        t["change"].append(dict(**key,earlier=before["complete"],now=after["complete"],**more,
           **direct,verified=after["all_restarts"],
           forecast=int(direct["net"]>0 and (stage!="reworded" or after["complete"]<20)),
           passed=int(after["passed"] and not direct["blocked"])))


def emit():
    t=defaultdict(list)
    tests,_,_=verified()
    for i in (1,2,3):
        for arm in MODELS:
            summarize(t,arm,i)
            physical(t,arm,i,tests)
    print("AFTERIMAGE",len(t["selection"]),len(t["attempts_single"]),len(t["decisions"]))
    for group,rows in t.items():
        if not rows:
            continue
        size=dict(proofs=1250,attempts=2200,assisted=2800,paired=3600).get(group)
        if not size:
            report.output("afterimage_"+group+".csv",rows)
        else:
            for j in range(0,len(rows),size):
                report.output("afterimage_"+group+"_%02d.csv"%(1+j//size),rows[j:j+size])


if __name__=="__main__":
    emit()
