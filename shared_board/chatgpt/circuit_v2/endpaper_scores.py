"""Validate private end-state receipts and count matched trajectories. No story text."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import endpaper_run as run
from endpaper_cases import AT,FIELDS,gate
import report


def get(p):
    return report.read(p.relative_to(report.DATA))


def collect(t,h,a,i,k):
    q=run.folder(h,a,i,k)
    if not q.is_dir():
        return
    tag=dict(actor=a,seed=i,course=k)
    for f in sorted(q.glob("*[0-9]/begin.json")):
        phase=f.parent
        ended=phase/"finished.json"
        halt=phase/"stopped.json"
        j=get(f)
        assert j["actor"]==a and j["course"]==k and j["seed"]==i
        assert j["phase"]==phase.name and not (ended.exists() and halt.exists())
        row=dict(**tag,phase=j["phase"],code=j["entry"],finished=int(ended.exists()),
                 stopped=int(halt.exists()),reason="",ticks=-1,seconds=-1,temperature=-1,
                 min_disk=-1,samples=0,source=run.digest(f))
        if halt.exists():
            end=get(halt)
            row.update(reason=end["reason"],seconds=end["seconds"])
        if ended.exists():
            end=get(ended)
            assert end["samples"]==run.digest(phase/"samples.jsonl")
            assert end["result"]==run.digest(q/"result.json") and end["setup"]==run.digest(q/"settings.json")
            import json
            obs=[json.loads(s) for s in (phase/"samples.jsonl").read_bytes().splitlines()]
            row.update(ticks=end["calls"],seconds=end["elapsed"],samples=len(obs),
                temperature=max(x["celsius"] for x in obs),min_disk=min(x["disk"] for x in obs))
        t["runs"].append(row)
    if not (q/"settings.json").exists():
        return
    p=run.original(h,a,i,k)
    cfg=get(q/"settings.json")
    assert cfg==run.spec(h,a,i,k)
    t["settings"].append(dict(**tag,exam=cfg["exam"],cuts=" ".join(map(str,cfg["cuts"])),
                  cap=cfg["cap"],graph=cfg["graph"],proof=cfg["proof"],source=cfg["source"],
                  **cfg["code"],config=run.digest(q/"settings.json")))
    rows=[]
    for panel in run.PANEL:
        if not (q/(panel+".json")).exists():
            continue
        extra,rec,_=run.verify_panel(q,p,panel,get)
        rows+=extra
        for item in rec["entries"]:
            t["traces"].append(dict(**tag,panel=panel,draw=item["draw"],initial=item["first"],
                end=item["final"],length=item["length"],active=item["active"],tape=item["trace"],
                source=rec["input"],output=rec["answers"],cases=rec["items"],seconds=rec["elapsed"],
                **{"at"+j:u for j,u in item["states"].items()}))
    full=(q/"result.json").exists()
    fresh=full and (q/"restart.json").exists() and any(r["finished"] and r["phase"].startswith("restart")
             and all(r[m]==v for m,v in tag.items()) for r in t["runs"])
    control=dict(**tag,complete=int(full),restarted=int(fresh))
    for r in rows:
        t["items"].append(dict(**control,**r))
    if not full:
        return
    doc=get(q/"result.json")
    assert doc==run.finish(q,rows)
    if fresh:
        assert get(q/"restart.json")==run.receipt(q,doc)
    t["effects"].extend(dict(**control,**r) for r in doc["counts"])
    t["qualification"].append(dict(**control,**doc["decision"],verified=int(fresh)*gate(rows)["loss_criterion"],
        source=run.digest(q/"result.json")))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in run.PARENTS:
            for k in run.COURSES:
                collect(t,report.DATA,a,i,k)
    for name,rows in t.items():
        by=576 if name=="items" else 1728
        for j in range(0,len(rows),by):
            path="endpaper_"+name+"_%02d.csv"%(1+j//by)
            report.output(path,rows[j:j+by])
            assert (report.HERE/"metrics"/path).stat().st_size<950000
    print("ENDPAPER",len(t["settings"]),len(t["items"]),sum(v["restarted"] for v in t["qualification"]))


if __name__=="__main__":
    emit()
