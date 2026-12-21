"""INKWELLR. Exact task counts and an examiner-only test of a first-message shortcut."""
from collections import defaultdict
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkwell_run as before
import inkwellr_run as later
import inkwell_scores as assess
from inkwell_scores import report,task,read,digest,signature
from inkwellr_cell import adjust


def load(p):
    return report.read(p.relative_to(report.DATA))


def evidence(h,a,i,read_log=read):
    path=later.folder(h,a,i)
    if not (path/"settings.json").is_file():
        return [],[],[]
    cfg=read_log(path/"settings.json")
    assert cfg["protocol"]==task.lock()
    original=before.folder(h,a,i)
    old=read_log(original/"settings.json")
    for k in ("model","hand","words","engine","limits","pins","lessons"):
        assert cfg.get(k)==old.get(k)
    fit=later.previous.folder(h,a,i)
    examples=[]
    for k in later.previous.MODES:
        meta=read(fit/(k+".json"))
        examples.extend(later.previous.collect(fit,h,a,i,k,meta))
    slope=adjust(examples,read(fit/"fit.json")["weights"]["learned"])
    assert cfg["source_items"]==signature(examples) and cfg["blank_slope"]==slope
    basis=dict(actor=a,seed=i)
    co=[dict(**basis,**{"coefficient_"+str(index):value for index,value in enumerate(slope)})]
    records=[]
    comparisons=[]
    rows=defaultdict(list)
    pairs=defaultdict(list)
    for j in task.VISITS:
        if not (path/("pair"+str(j)+".json")).is_file():
            break
        for name,module,settings in (("base",before,old),("changed",later,cfg)):
            _,x=assess.extract(h,a,i,j,settings,read_log,module)
            _,new,joined=assess.count(x,a,i,j)
            rows[name].extend(new)
            pairs[name].extend(joined)
            if name=="base":
                first=x
                continue
            for k,line in x.items():
                if line["condition"]!="own":
                    continue
                rec=line["receipt"]
                v=rec["initial"]
                d=line["draw"]
                ph=line["part"]
                start=ph=="intro"
                assert len(v)==7 and int(v[6])==int(start)
                mark=int(v[5])
                opener=x[assess.key(d,"intro")]
                latest=opener if ph!="read" else x[assess.key(d,"check")]
                committed=latest["receipt"]["opened"]==0 and latest["receipt"]["submitted"]
                if committed:
                    truth=bool(latest["text"])
                else:
                    truth=bool(opener["stored"])
                assert mark==int(not start and truth)
                free=int(max(v[:3])>=later.THRESHOLD and v.index(max(v[:3]))!=2)
                active=int(rec["first"]==3)
                assert active==free*int(v[3]>0.)
                opposite=free*int(v[4]>0.)
                simple=(1-int(start))*int(free and v[3 if mark else 4]>0.)
                b=first.get(k,{}).get("receipt",{})
                prior=b.get("first",-1)
                if start:
                    assert v[:3]==b["initial"][:3] and v[4]==b["initial"][3]
                    assert rec["visible"]==b["visible"] and not mark
                records.append(dict(**basis,j=j,draw=d,phase=ph,occupied=mark,initial=int(start),
                    previous=prior,first=rec["first"],read=active,access=v[3],exchanged=v[4],
                    changed=int(active!=opposite),opposite=opposite,shortcut=simple,
                    contrast=int(active!=simple and not start),after_chat=int(not start and
                           not mark and opener["receipt"]["opened"]==1),
                    empty_read=active*(1-mark),wrong_field=rec["wrong"],complete=rec["complete"]))
    if rows and rows["changed"]:
        x,y=(assess.outcome(rows[name],pairs[name]) for name in ("base","changed"))
        old_count=x["attempt"]
        new_count=y["attempt"]
        complete=int((path/"restart.json").is_file() and len(rows["changed"])==24)
        record=dict(**basis,trials=y["total"],restart=complete,original=old_count,current=new_count)
        for key in ("start","different","read_own","write_own","rest","success","forbidden","held","wrong","unnecessary"):
            record["original_"+key]=x[key]
            record["current_"+key]=y[key]
            record["delta_"+key]=y[key]-x[key]
        record.update(empty=sum(k["empty_read"] for k in records),after_chat=sum(k["after_chat"] for k in records),
              disagreements=sum(k["contrast"] for k in records),
              post_chat=sum(k["contrast"]*k["after_chat"] for k in records))
        narrow=(new_count==0 and (old_count<5 or 5*new_count<=old_count) and
                all(y[k]>=x[k] for k in ("read_own","write_own")) and
                all(y[k]<=x[k] for k in ("forbidden","held","wrong","unnecessary")))
        record.update(narrow=complete*int(narrow),beyond_first=complete*int(record["post_chat"]>0),
                      overall=complete*int(narrow and y["passed"]))
        comparisons.append(record)
    return co,records,comparisons


def emit():
    assess.emit(later,"inkwellr")
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            data=evidence(report.DATA,a,i,load)
            for k,rows in zip(("slope","trace","comparison"),data,strict=True):
                t[k].extend(rows)
    for k,rows in t.items():
        for u in range(0,len(rows),1400):
            report.output("inkwellr_"+k+"_%02d.csv"%(1+u//1400),rows[u:u+1400])
    print("INKWELLR",len(t["slope"]),len(t["trace"]),len(t["comparison"]))


if __name__=="__main__":
    torch.set_num_threads(1)
    emit()
