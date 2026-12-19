"""Summarise synthetic guard invariants without running a controller."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    probes=[]
    cases=[]
    for stage in ("before","after"):
        path=Path("v2guard"+stage)/"virtual.json"
        if not (report.DATA/path).exists():
            continue
        m=report.read(path)
        assert not (m["usd"] or m["os_input"] or m["updates"])
        assert m["before"]==(stage=="before") and len(m["device"])==64
        assert [r["integer"] for r in m["probe"]]==[False,True]
        for r in m["probe"]:
            probes.append(dict(stage=stage,device_sha=m["device"],**r))
        if m["before"]:
            assert not m["series"]
            continue
        assert [(r["seed"],r["integer"]) for r in m["series"]]==[
            (k,i) for k in (1,2,3) for i in (False,True)]
        for r in m["series"]:
            assert r["histories"]==r["positive"]+r["negative"]==1024
            assert 0<r["positive"]<1024
            assert r["events"]==2048+r["negative"]
            cases.append(dict(run=path.parent.name,device_sha=m["device"],seed=r["seed"],
                integer=r["integer"],histories=1024,positive=r["positive"],negative=r["negative"],
                events=r["events"],failures=len(r["errors"]),first=r["errors"][:1] or ""))
    for key,rows in (("probe",probes),("trials",cases)):
        if rows:
            report.output("virtual_"+key+".csv",rows)


if __name__=="__main__":
    emit()
