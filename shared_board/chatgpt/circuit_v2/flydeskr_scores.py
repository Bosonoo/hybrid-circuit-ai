"""FLYDESKR. Score resumed paired visits and matched changes. No draft text leaves this machine."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydesk_scores as earlier
import flydeskr_run as new
from flydesk_scores import task,key,signature,report,digest,read
H=report.DATA
PATHS=("intro","quiet","write","check","read")
NAMES=("opening","rest","continuation","ack","later")


def source(p):
    return report.read(p.relative_to(H))


def table(rows):
    z={(r["draw"],r["phase"],r["arm"]):r for r in rows}
    assert len(z)==len(rows)
    return z


def indicators(a,i,j,old_doc,now_doc):
    prev=table(earlier.count(old_doc,a,i,j)[0])
    now=table(earlier.count(now_doc,a,i,j)[0])
    rows=[]
    for d in task.SAMPLES:
        aligned=True
        for k in PATHS:
            t=d,k,"own"
            if t not in prev and t not in now:
                continue
            b=prev.get(t,{})
            u=now.get(t,{})
            before=old_doc.get(key(d,k),{}).get("receipt",{}).get("initial",[])
            raw=now_doc.get(key(d,k),{}).get("receipt",{}).get("initial",[])
            assert len(before) in (0,11) and len(raw) in (0,15)
            same_input=int(aligned and bool(u and b))
            if same_input:
                assert before[:10]==raw[:10] and before[10]==raw[11]
            permitted=prior=present=shifted=control=-1
            if raw:
                permitted,prior,present,shifted,control=raw[10:]
                assert permitted==int(prior and present<new.body.protect.THRESHOLD)
                assert control==int(prior and shifted<new.body.protect.THRESHOLD)
            fixed=int(same_input and u["first"]==b["first"])
            moved=int(bool(u and b) and u["moved"]==b["moved"])
            text=int(bool(u and b) and u["output"]==b["output"])
            if fixed:
                assert moved and text and b["success"]==u["success"]
            if k=="check":
                aligned=bool(fixed)
            old=int(b.get("success",0))
            hit=int(u.get("success",0))
            rows.append(dict(actor=a,seed=i,j=j,draw=d,phase=k,
                 before=int(bool(b)),after=int(bool(u)),paired=same_input,fixed=fixed,
                 earlier=old,hit=hit,gained=(1-old)*hit,lost=old*(1-hit),motion=moved,reply=text,
                 prior=int(prior),proposed=int(permitted),shifted=int(control),evidence=present,
                 rotated=shifted,veto=int(prior==1 and not permitted),
                 sham_veto=int(prior==1 and not control),
                 old_view=b.get("view",0),new_view=u.get("view",0),
                 old_ticks=b.get("ticks",0),new_ticks=u.get("ticks",0),
                 old_raw=b.get("total_raw",0),new_raw=u.get("total_raw",0),
                 old_applied=b.get("applied",0),new_applied=u.get("applied",0)))
    return rows


def tally(items):
    fields="before after paired fixed earlier hit gained lost motion reply veto sham_veto old_view new_view old_ticks new_ticks old_raw new_raw old_applied new_applied"
    out={k:sum(r[k] for r in items) for k in fields.split()}
    assert out["earlier"]+out["gained"]-out["lost"]==out["hit"]
    return out


def inspect(t,a,i):
    q=new.folder(H,a,i)
    p=new.prior.folder(H,a,i)
    if not (q/"settings.json").is_file():
        return
    cfg=source(q/"settings.json")
    base=source(p/"settings.json")
    assert all(cfg[k]==v for k,v in new.spec(H,a,i).items())
    assert all(base[k]==cfg[k] for k in ("practice","right","confident","words","hand","added","pins"))
    compare=[]
    count=0
    original=[]
    current=[]
    for j in task.VISITS:
        if not (q/("pair"+str(j)+".json")).is_file():
            break
        _,old=earlier.extract(H,a,i,j,base,source)
        _,change=earlier.extract(H,a,i,j,cfg,source,new)
        count+=1
        compare.extend(indicators(a,i,j,old,change))
        original.extend(earlier.count(old,a,i,j)[1])
        current.extend(earlier.count(change,a,i,j)[1])
    if not count:
        return
    t["matched"].extend(compare)
    home={}
    for k in PATHS:
        marks=[x for x in compare if x["phase"]==k]
        home[k]=tally(marks)
        t["change"].append(dict(actor=a,seed=i,pairs=count,phase=k,
                  **home[k],receipt=signature(marks)))
    n=sum(x["success"] for x in current)
    b=sum(x["success"] for x in original)
    newold=sum(x["success"]*(1-y["success"]) for x,y in zip(original,current,strict=True))
    oldnew=sum(y["success"]*(1-x["success"]) for x,y in zip(original,current,strict=True))
    assert n==b+oldnew-newold
    ok=int((q/"restart.json").is_file() and count==len(task.VISITS))
    acks=home["check"]["hit"]-home["check"]["earlier"]
    no_harm=int(all(r["lost"]==0 for r in home.values()))
    criterion=int(acks>=4 and n-b>=4 and no_harm and ok)
    result=next(r for r in t["summary"] if r["actor"]==a and r["seed"]==i and r["without_boundary"]==0)
    assert result["success"]==n and result["restart"]==ok
    t["decision"].append(dict(actor=a,seed=i,pairs=count,restart=ok,baseline=b,success=n,
           gained=oldnew,lost=newold,delta=acks,safety=no_harm,revised=criterion,
           qualified=criterion*result["decision"]*result["confirmed"],receipt=signature(compare)))


def emit():
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            earlier.inspect(t,H,a,i,source,new)
            inspect(t,a,i)
    for k,rows in t.items():
        step=420 if k=="visits" else 850
        for j in range(0,len(rows),step):
            file="flydeskr_"+k+"_%02d.csv"%(j//step+1)
            report.output(file,rows[j:j+step])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("FLYDESKR",len(t["settings"]),len(t["decision"]),len(t["visits"]))


if __name__=="__main__":
    emit()
