"""Recompute BOOKCLUB from committed reading notes and private source hashes."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import bookclub as task
from bookclub_show import assignment


def export(h,i,get,data):
    p=task.folder(h,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    completed=int((p/"result.json").is_file())
    task.locked(h,i,get)
    written=[(p/("marked"+str(j)+".json")).exists() for j in range(len(task.SITES))]
    assert all(written) or not completed
    data["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="sites"},
             seal=task.digest(p/"settings.json"),complete=completed,reviewed=sum(written)))
    for j,v in enumerate(cfg["sites"]):
        rec=dict(seed=i,site=j+1,**v,request=task.signature(assignment(j)))
        data["sites"].append(rec)
        if written[j]:
            marks=get(p/("marked"+str(j)+".json"))
            assert marks["row"]==j and marks["setup"]==task.digest(p/"settings.json")
    if not completed:
        return
    datarec=get(p/"result.json")
    assert datarec==task.decode(h,i,get)
    data["grades"].extend(datarec["rows"])
    data["totals"].extend(dict(seed=i,arm=k,**v) for k,v in datarec["totals"].items())
    data["decision"].append(dict(seed=i,result=task.digest(p/"result.json"),**datarec["decision"]))
    seen=[p/("reader"+str(k)+".json") for k in range(len(task.SITES))]
    if not any(path.exists() for path in seen):
        return
    assert all(path.exists() for path in seen)
    def other(path):
        if path.parent==p and path.name.startswith("marked"):
            return get(p/path.name.replace("marked","reader"))
        return get(path)
    repeat=task.decode(h,i,other)
    data["second"].extend(repeat["rows"])
    data["second_totals"].extend(dict(seed=i,arm=k,**v) for k,v in repeat["totals"].items())
    receipt=task.signature([task.digest(path) for path in seen])
    data["second_decision"].append(dict(seed=i,result=receipt,**repeat["decision"]))
    pairs=list(zip(datarec["rows"],repeat["rows"],strict=True))
    for before,after in pairs:
        assert all(before[z]==after[z] for z in ("article","letter","site","seed","arm","j","draw"))
    for measure in (*task.SCALE,*task.CHECK,"total"):
        differences=[b[measure]-a[measure] for a,b in pairs]
        data["agreement"].append(dict(seed=i,measure=measure,n=len(pairs),same=differences.count(0),
               above=sum(x>0 for x in differences),below=sum(x<0 for x in differences),
               absolute=sum(abs(x) for x in differences)))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        export(h,i,lambda p: report.read(p.relative_to(h)),data)
    for name,rows in data.items():
        report.output("bookclub_"+name+".csv",rows)
    print("BOOKCLUB",len(data["settings"]),len(data["grades"]),len(data["decision"]))


if __name__=="__main__":
    emit()
