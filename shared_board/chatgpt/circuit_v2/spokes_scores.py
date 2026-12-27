"""Export only exam choices, distance summaries, hashes and measured costs."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import spokes_run as s
import test_spokes_public as v
from education_scores import has,indexed


def collect(t,i,a):
    d=s.site(Path(),i,a)
    if not has(d/"exam.json"):return
    cfg,proof=indexed(d/"exam.json")
    x=cfg["proof"]
    assert x["code"]==s.code()and i==x["seed"]and a==x["arm"]
    reader=s.g if a in s.c.MODES else s.f
    parent=reader.site(report.DATA,i,a)
    for k in ("fit","check"):assert s.sha(parent/(k+".json"))==x[k]
    mark=dict(seed=i,arm=a,file=proof,confirmed=0,seconds=cfg["seconds"])
    t["attempts"].append(mark)
    if not has(d/"repeat.json"):return
    back,w=indexed(d/"repeat.json")
    assert back["proof"]==x
    mark["confirmed"]=1
    row={k:item for k,item in x.items()if k not in ("code","data")}
    t["repeats"].append(dict(**row,code=s.c.seal(x["code"]),proof=s.c.seal(x),again=w,seconds=back["seconds"]))
    for row in x["data"]:t["measures"].append(dict(seed=i,arm=a,**row))


def emit():
    t=defaultdict(list)
    for a in v.ARMS:
        for i in (1,2,3):collect(t,i,a)
    v.check(t)
    for k in (*v.RAW,*v.DERIVED):
        if t[k]:report.output(f"spokes_{k}_001.csv",t[k])
    print("SPOKES",len(t["fits"]),t["decision"])


if __name__=="__main__":emit()
