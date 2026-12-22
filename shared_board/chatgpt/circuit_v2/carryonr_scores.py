"""CARRYONR. Score the new uninterrupted fork, the whole interrupted visit and its controls."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carryon_scores as before
import carryonr_run as run
from carryonr_run import src,task,key,trial,digest,signature
from carryon_scores import get,report,H

STAGES=("intro","check","write","read","quiet")
CHANGE=("start","aside","was","own","remembered","history","strict","new_pair","called")


def ask(x):
    return int(bool(x and x["receipt"]["first"]==3))


def verify_direct(past,immediate):
    if immediate is None:
        assert key(0,"intro") in past and key(1,"intro") in past
        return
    d=immediate["draw"]
    old=past[key(d,"write","forced" if ask(immediate) else "deny")]["receipt"]
    a=immediate["receipt"]
    assert (old["before"],old["visible"],old["moved"],old["output"])==(
           a["before"],a["visible"],a["moved"],a["output"])


def changes(old,now,ack_changes):
    assert len(old)==len(now)==len(ack_changes)
    result={}
    for k in CHANGE:
        result[k+"_gain"]=sum((1-x[k])*y[k] for x,y in zip(old,now,strict=True))
        result[k+"_loss"]=sum(x[k]*(1-y[k]) for x,y in zip(old,now,strict=True))
        result[k+"_net"]=result[k+"_gain"]-result[k+"_loss"]
    z=before.summary(now)
    n=sum(ack_changes)
    active=int(len(now)==24 and min(result["own_net"],result["history_net"])>=4 and
             not result["own_loss"] and min(result[k+"_net"] for k in ("was","aside","remembered"))>=-1
             and not n and z["clean"] and not z["alt_violations"])
    return dict(**result,extra_ack=n,repair=active)


def inspect(t,h,a,i):
    q=run.folder(h,a,i)
    if not (q/"settings.json").is_file():
        return
    config=run.spec(h,a,i,get)
    assert config==get(q/"settings.json")
    p=src.folder(h,a,i)
    original=get(p/"settings.json")
    b=run.older.folder(h,a,i)
    parent=get(b/"settings.json")
    meta=dict(actor=a,seed=i)
    t["settings"].append(dict(**meta,signature=signature(config),source=config["baseline"],hand=config["hand"],
                 code=signature(config["files"]),task=config["protocol"],parent=config["parent"]))
    prior_ok=[]
    now_ok=[]
    extra=[]
    hashes=[]
    for j in task.VISITS:
        item=q/f"pair{j}.json"
        if not item.exists():
            break
        _,old=trial.extract(h,a,i,j,original,get,src)
        pc,earlier=trial.extract(h,a,i,j,parent,get,run.older)
        doc,sheet=trial.extract(h,a,i,j,config,get,run)
        assert doc["earlier"]==pc["earlier"]==digest(p/item.name)
        hashes.append(digest(item))
        for x in sheet.values():
            m=x["receipt"]
            t["events"].append(dict(**meta,j=j,draw=x["draw"],phase=x["part"],arm=x["condition"],
                   reused=int("shared" in x),**{k:m[k] for k in (
                   "before","visible","owner","first","choice","view","page_calls","appeared","light",
                   "opened","raw","total_raw","presses","applied","dropped","misses","wrong","double",
                   "early","submitted","ticks","ink","down","complete","review","output","moved")}))
        start=dict(old)
        later={k:v for k,v in sheet.items() if v["part"] in run.AFTER[2:] and v["condition"]!="direct"}
        for d in task.SAMPLES:
            intro=sheet[key(d,"intro")]
            prev=old[key(d,"intro")]
            for col in ("moved","output","review","before","visible"):
                assert intro["receipt"][col]==prev["receipt"][col]
            start[key(d,"intro")]=intro
            for name,code in (("check",key(d,"check")),("write",key(d,"write","direct"))):
                assert (code in sheet)==(key(d,name) in old)
                if code in sheet:
                    assert sheet[code]["receipt"]["before"]==intro["receipt"]["review"]
                    assert sheet[code]["doc"]==intro["stored"]
                    start[key(d,name)]=sheet[code]
            verify_direct(old,sheet.get(key(d,"write","direct")))
            if key(d,"write") in later:
                assert doc["parents"][str(d)]==doc["checkpoints"][f"aside{j}_{d}"]
                goal=later[key(d,"write")]
                ctl=later[key(d,"write","forced" if ask(goal) else "deny")]
                assert all(goal["receipt"][col]==ctl["receipt"][col] for col in ("before","visible","moved","output"))
        names=[task.author(task.row(j,c),sheet[key(c,"intro")]["text"],sheet[key(c,"intro")]["receipt"])
               for c in task.SAMPLES]
        for d in task.SAMPLES:
            case=task.row(j,d)
            pre=before.match(case,names,d,old,earlier)
            post=before.match(case,names,d,start,later)
            assert pre["start"]==post["start"]
            tag=dict(**meta,j=j,draw=d)
            prior_ok.append(dict(**tag,**pre))
            now_ok.append(dict(**tag,**post))
            past=ask(old.get(key(d,"check")))
            current=ask(start.get(key(d,"check")))
            extra.append((1-past)*current)
            t["cases"].append(dict(**tag,**post,ack_before=past,ack_after=current,
                   **{"prior_"+k:pre[k] for k in CHANGE},proof=hashes[-1],trace=doc["movement"]))
    if not hashes:
        return
    done=restored=0
    if len(hashes)==12:
        for name in ("result","restart"):
            fp=q/(name+".json")
            if not fp.is_file():
                break
            restored=int(name=="restart")
            assert get(fp)==dict(config=digest(q/"settings.json"),checks=hashes,restored=restored)
            done=1
    summary=before.summary(now_ok)
    change=changes(prior_ok,now_ok,extra)
    target=int(all(summary[k] for k in ("sequence","choice","benefit","novel")))
    t["summary"].append(dict(**meta,complete=done,restart=restored,passed=restored*target,
              **summary,inputs=signature(hashes)))
    t["change"].append(dict(**meta,complete=done,restart=restored,n=len(now_ok),**change,
                          confirmed=change["repair"]*restored,receipt=signature(hashes)))


def emit():
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            inspect(t,H,a,i)
    for name,items in t.items():
        for j in range(0,len(items),650):
            path="carryonr_"+name+"_%02d.csv"%(1+j//650)
            report.output(path,items[j:j+650])
            assert (report.HERE/"metrics"/path).stat().st_size<940000
    print("CARRYONR",len(t["settings"]),len(t["cases"]),len(t["events"]))


if __name__=="__main__":
    emit()
