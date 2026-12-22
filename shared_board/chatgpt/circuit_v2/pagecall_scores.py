"""PAGECALL. Recreate individual masks and decisions without storing content."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import pagecall_run as run
from pagecall_run import task,cell,digest


def emit():
    t=defaultdict(list)
    h=report.DATA
    def load(p):
        return report.read(p.relative_to(h))
    assert task.check()==run.LOCK
    for seed in (1,2,3):
        for actor in task.ACTORS:
            p=run.folder(h,seed,actor)
            if not (p/"settings.json").exists():
                continue
            cfg=load(p/"settings.json")
            expected=run.configuration(h,seed,actor,load)
            assert cfg["package"].split("+")[0]==expected["package"].split("+")[0]
            assert cfg==dict(expected,package=cfg["package"])
            tag=dict(seed=seed,actor=actor,restored=int((p/"restart.json").exists()))
            t["settings"].append(dict(**tag,setup=digest(p/"settings.json"),source=cfg["prior"],
               weights=cfg["model"],lock=cfg["lock"],penalty=cfg["cost"],ridge=cfg["ridge"],
               salt=cfg["salt"],histories=512,program=cfg["files"]["pagecall_run"]))
            if not (p/"contact.json").exists():
                continue
            fit=load(p/"contact.json")
            assert fit["setup"]==digest(p/"settings.json")
            for m,weights in fit["weights"].items():
                t["calibration"].append(dict(**tag,method=m,seconds=fit["elapsed"],extra=len(weights),
                       **fit["eligible"],receipt=digest(p/"contact.json")))
            if not (p/"result.json").exists():
                continue
            out=load(p/"result.json")
            receipt=run.receipt(p,out)
            if tag["restored"]:
                assert load(p/"restart.json")==receipt
            for key in ("summary","decisions"):
                t[key].extend(dict(**tag,**row) for row in out["score"][key])
            for panel in task.PANELS:
                for state in task.CONDITIONS:
                    item=out["events"][panel][state]
                    for m,packed in item["mask"].items():
                        t["masks"].append(dict(**tag,panel=panel,condition=state,mask=m,bits=packed,
                                   result=receipt["result"],decision=item["decision"],values=item["values"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1200):
            name="pagecall_"+k+"_%02d.csv"%(j//1200+1)
            report.output(name,rows[j:j+1200])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("PAGECALL",len(t["masks"]),len(t["summary"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
