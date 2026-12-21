"""Verify both restored bodies and every uncertainty or occlusion summary."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import revisit as study
from revisit import KINDS,task,settings,digest,signature,summarize,scored,folder


def evidence(t,h,a,i,k,load):
    p=folder(h,a,i,k)
    if not (p/"settings.json").exists():
        return
    cfg=load(p/"settings.json")
    assert cfg==settings(h,a,i,k)
    tag=dict(actor=a,seed=i,version=k)
    t["settings"].append(dict(**{n:v for n,v in cfg.items() if n!="code"},
        **{"source_"+m:v for m,v in cfg["code"].items()},setup=digest(p/"settings.json")))
    if not (p/"result.json").exists():
        return
    r=load(p/"result.json")
    assert r["settings"]==signature(cfg) and r["totals"]==summarize(r)
    matches={(v["j"],v["part"]):v for v in r["matches"]}
    assert len(matches)+len(r["absent"])==24
    assert len(r["choices"])==2*len(matches)
    for key,row in matches.items():
        data=[x for x in r["choices"] if (x["j"],x["part"])==key]
        assert [x["draw"] for x in data]==[0,1]
        assert row==dict(j=key[0],part=key[1],**scored(data,data))
        for rec in data:
            assert rec["same"]==rec["ask"] and rec["gate"]==rec["sham"]
            assert rec["active"]*int(rec["swapped"]>0)==rec["would"]
    t["totals"].append(dict(**tag,**r["totals"],proof=digest(p/"result.json")))
    for name in ("choices","absent","matches","menu"):
        t[name].extend(dict(**tag,**v) for v in r[name])


def emit():
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            for k in KINDS:
                evidence(t,report.DATA,a,i,k,lambda p:report.read(p.relative_to(report.DATA)))
    print("REVISIT",len(t["totals"]),len(t["choices"]),len(t["matches"]),len(t["menu"]))
    for key,records in t.items():
        for j in range(0,len(records),840):
            report.output("revisit_"+key+"_%02d.csv"%(1+j//840),records[j:j+840])


if __name__=="__main__":
    emit()
