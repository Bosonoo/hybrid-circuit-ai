"""Rebuild the complete paired manuscript census. Never emit the text or a target."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import chaptermark_run as run
from chaptermark_run import digest,PARENTS,PANEL,COURSES,N,signature


def parts(h,a,i,k,get,data):
    p=run.folder(h,a,i,k)
    cfg=get(p/"settings.json")
    assert cfg==run.config(h,a,i,k,get)
    r=get(p/"result.json")
    receipt=get(p/"restart.json")
    assert receipt==run.proof(p,r)
    assert r==run.result(p,r["pairs"])
    assert r["pairs"]==[row for panel in PANEL for row in run.select(run.source(h,a,i,k),panel,True)]
    assert len(r["pairs"])==4*N*4
    key=dict(writer=a,seed=i,course=k)
    data["settings"].append(dict(**key,lock=cfg["lock"],source=cfg["origin"],setup=receipt["inputs"],
        writer_replay=cfg["replay"],replay=digest(p/"restart.json"),code=cfg["code"],cases=cfg["cases"],
        result=receipt["source"],rows=receipt["count"],evidence=receipt["evidence"]))
    for panel in PANEL:
        data["sources"].append(dict(**key,panel=panel,**cfg["inputs"][panel]))
    for name in ("pairs","totals"):
        data[name].extend(dict(**key,**row) for row in r[name])


def emit():
    assert not sys.flags.optimize
    data=defaultdict(list)
    h=report.DATA
    for i in (1,2,3):
        for a in PARENTS:
            for k in COURSES:
                parts(h,a,i,k,lambda p:report.read(p.relative_to(h)),data)
    assert len(data["pairs"])==3456
    for kind,values in data.items():
        for start in range(0,len(values),1100):
            title="chaptermark_"+kind+"_%02d.csv"%(start//1100+1)
            report.output(title,values[start:start+1100])
            assert (report.HERE/"metrics"/title).stat().st_size<950000
    print("CHAPTERMARK",len(data["settings"]),len(data["pairs"]))


if __name__=="__main__":
    emit()
