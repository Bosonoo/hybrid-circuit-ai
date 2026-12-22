"""BOOKEND. Public counters, never the stored draft, answer, screen or action tape."""
from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import bookend_run as m
from bookend_run import task,source,digest,read,signature


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(t,h,a,i):
    p=m.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    k=m.settings(h,a,i,get)
    assert all(cfg[name]==value for name,value in k.items())
    t["settings"].append(dict(**{j:v for j,v in cfg.items() if j!="files"},
             code=signature(cfg["files"]),file=digest(p/"settings.json")))
    t["code"].extend(dict(actor=a,seed=i,module=j,sha256=v) for j,v in cfg["files"].items())
    tags=dict(actor=a,seed=i)
    records=[]
    pilot=[]
    for v in task.PANEL:
        b=source.ending.original(h,a,i,"open")/(v+".json")
        assert digest(b.with_suffix(".private"))==get(b)["proof"]
        books=read(b.with_suffix(".private"))
        for d in task.ROWS:
            for j in task.COHORT:
                slot=m.token(v,d,j)
                path=p/(slot+".json")
                if not path.exists():
                    continue
                rec=get(path)
                assert rec==m.replay_existing(path,cfg)
                doc=read(path.with_suffix(".private"))
                controls,summary=m.evidence(v,d,j,books,doc)
                assert summary==rec["result"] and controls==rec["controls"]
                assert (v,j,d)==(rec["panel"],rec["j"],rec["draw"])
                assert rec["route"]==signature(task.page(v,j,d))
                assert rec["config"]==signature(cfg)
                records.append(rec)
                if j in task.PILOT:
                    pilot.append(rec)
                    assert rec["saved"]==digest(path.with_suffix(".pt"))
                tag=dict(**tags,panel=v,j=j,draw=d)
                t["visits"].append(dict(**tag,**summary,chars=rec["letters"],prior=rec["previous"],
                           sample=rec["text"],motion=rec["movement"],state=rec["source"],
                           draft=digest(b),start=rec["memory"],record=digest(path),saved=rec["saved"]))
                for kind in task.MODES:
                    s=doc[kind]["receipt"]
                    grade=dict(controls[kind]["grade"])
                    grade["displayed"]=grade.pop("appeared")
                    fields=("first","owner","choice","closed","view","page_calls","light","appeared",
                            "loaded","opened","menu","menu_hits","menu_held","moving","quiet",
                            "restored","presses","total_raw","applied","misses","submitted","dropped",
                            "typed","wrong","early","double","down","ticks","ink","complete")
                    t["steps"].append(dict(**tag,mode=kind,**grade,**{key:s[key] for key in fields},
                           **{"key_"+z:r for z,r in s["delivery"].items()},tape=s["moved"],answer=s["output"],
                           before=s["before"],after=s["review"],first_frame=s["visible"],page=s["page"],
                           levels=signature(s["initial"])))
    if len(pilot)==4 and (p/"pilot.json").is_file():
        earlier=get(p/"pilot.json")
        assert earlier==m.finish(cfg,pilot)
        t["pilot"].append(dict(**tags,**earlier["totals"],proof=earlier["pairs"]))
    if len(records)==48 and (p/"result.json").is_file():
        done=get(p/"result.json")
        assert done==m.finish(cfg,records)
        restarted=int((p/"restart.json").exists())
        if restarted:
            assert m.proof(p,cfg,pilot)==get(p/"restart.json")
        t["final"].append(dict(**tags,**done["totals"],proof=done["pairs"],
                restart=restarted,passed=restarted*done["eligible"]))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in m.PARENTS:
            inspect(t,report.DATA,a,i)
    for k,rows in t.items():
        n=720
        for j in range(0,len(rows),n):
            path="bookend_"+k+"_%02d.csv"%(j//n+1)
            report.output(path,rows[j:j+n])
            assert (report.HERE/"metrics"/path).stat().st_size<950000
    print("BOOKEND",len(t["settings"]),len(t["visits"]),len(t["final"]))


if __name__=="__main__":
    emit()
