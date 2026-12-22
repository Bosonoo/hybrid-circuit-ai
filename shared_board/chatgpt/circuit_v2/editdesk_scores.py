"""EDITDESK. Recount both histories including invalid openings and missed actions."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import editdesk_run as r
import editdesk_measure as m
from editdesk_run import task,src,trial,key,signature,digest


def inspect(t,h,a,i,get):
    p=r.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=r.spec(h,a,i,get)
    assert get(p/"settings.json")==cfg
    tag=dict(actor=a,seed=i)
    t["inputs"].append(dict(**tag,source=cfg["source"],earlier=cfg["earlier"],hand=cfg["hand"],
         deck=cfg["protocol"],environment=cfg["engine"],code=signature(cfg["files"]),settings=signature(cfg)))
    q=src.folder(h,a,i)
    rows=[]
    pairs=[]
    checks=[]
    for j in task.VISITS:
        path=p/("pair"+str(j)+".json")
        if not path.exists():
            continue
        prev,base=trial.extract(h,a,i,j,get(q/"settings.json"),get,src)
        d,tape=trial.extract(h,a,i,j,cfg,get,r)
        assert d["earlier"]==cfg["starts"][j]==digest(q/path.name)
        checks.append(digest(path))
        t["panels"].append(dict(**tag,j=j,visits=len(tape),prior=d["earlier"],evidence=checks[-1],
               moves=d["movement"],data=d["text"],states=signature(d["checkpoints"])))
        for k in task.SAMPLES:
            e=base[key(k,"intro")]
            other=base[key(1-k,"intro")]
            u,v=(m.measure(j,k,event,e,other,tape) for event in task.EVENTS)
            rows.extend((u,v))
            pairs.append(m.contrast(u,v))
            if e["receipt"]["complete"]:
                l,z=[tape[key(k,"check",r.label(event))] for event in task.EVENTS]
                assert l["cursor"]==z["cursor"] and l["doc"]==z["doc"]
                assert l["receipt"]["visible"]!=z["receipt"]["visible"]
                for event,result in zip(task.EVENTS,(u,v),strict=True):
                    assert (event+str(j)+"_"+str(k) in d["checkpoints"])==bool(result["reached"])
        for name,x in tape.items():
            s=x["receipt"]
            t["events"].append(dict(**tag,j=j,segment=name,part=x["part"],draw=x["draw"],
                reused=x.get("reused",0),**{k:s[k] for k in ("owner","first","choice","view","light",
                "opened","total_raw","presses","applied","wrong","early","down","double","submitted",
                "complete","ticks","before","review","visible","moved","output")}))
    done=0
    again=0
    for phase,status in enumerate(("result","restart")):
        path=p/(status+".json")
        if path.exists():
            assert len(checks)==12
            assert get(path)==dict(config=digest(p/"settings.json"),restored=phase,checks=checks)
            if phase:
                again=1
            else:
                done=1
    assert again<=done
    if pairs:
        for name,records in (("cases",rows),("pairs",pairs)):
            t[name].extend(dict(**tag,**x) for x in records)
        summary=m.total(rows,pairs)
        t["summary"].append(dict(**tag,**summary,complete=done,restarted=again,qualified=again*summary["passed"]))


def emit():
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            inspect(t,report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)))
    for k,b in t.items():
        for z in range(0,len(b),1152):
            f="editdesk_"+k+"_%02d.csv"%(1+z//1152)
            report.output(f,b[z:z+1152])
            assert (report.HERE/"metrics"/f).stat().st_size<920000
    print("EDITDESK",len(t["cases"]),len(t["pairs"]),len(t["events"]))


if __name__=="__main__":
    emit()
