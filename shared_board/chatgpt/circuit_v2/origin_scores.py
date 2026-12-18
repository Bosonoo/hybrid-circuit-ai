"""Re-evaluate causal stage attribution without silently regrading a miss."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def decision():
    rows=[]
    lines=Counter()
    for p in sorted(report.DATA.glob("v2reply*/permission_[0-9]*_[0-9].json")):
        info=read(p.parent/"settings.json")
        z=read(p)
        measured=[x for x in z["rows"] if x["valid"]]
        assert sum(x["complete"] for x in measured)==z["summary"]["complete"]
        stages=Counter()
        for t in measured:
            if t["complete"]:
                continue
            why=("prefix" if not t["prefix"] else "read" if not t["read"] else
                 "opposite" if t["wrong_direction"] else "withheld" if not t["direction"] else "after_decision")
            stages[why]+=1
            lines[(info["stage"],info["seed"],info["split"],t["text"],t["first"],why)]+=1
        rows.append(dict(run=p.parent.name,**report.subset(info,"seed stage split device checkpoint"),
          origin=z["origin"],block=z["block"],n=len(measured),complete=z["summary"]["complete"],
          **{k:stages[k] for k in ("prefix","read","opposite","withheld","after_decision")}))
    causes=[dict(stage=stage,seed=seed,split=split,text=t,observed=old,step=why,count=count)
            for (stage,seed,split,t,old,why),count in sorted(lines.items())]
    return rows,causes


def emit():
    duties,causes=decision()
    grades=[]
    results=[]
    folds=[]
    questions=[]
    examples=[]
    for p in sorted(report.DATA.glob("v2origin*/origin.json")):
        x=read(p)
        assert x["privileged"] and not x["os_input"] and not x["usd"] and not x["updates"]
        meta=dict(run=p.parent.name,**report.subset(x,"seed checkpoint controls origin"))
        for name,screen in x["scores"].items():
            gate=x["gates"][name]
            assert gate["unauthorized"]==sum(v["wrong_release"] for v in screen.values())
            assert not gate["eligible"] or (gate["earlier"] and gate["all_bare"] and gate["new_start"] and
                                      not gate["unauthorized"] and not gate["losses"])
            grades.append(dict(**meta,model=name,**gate))
            for panel,r in screen.items():
                assert r["n"]==r["complete"]+len(r["errors"])
                results.append(dict(**meta,model=name,bank=panel,**{k:v for k,v in r.items() if k!="errors"}))
        for r in x["folds"]:
            folds.append(dict(**meta,**r))
        for r in x["blocked"]:
            assert r["discrepancies"][r["first"]]>x["bound"]
            assert all(v<=x["bound"] for v in r["discrepancies"][:r["first"]])
            questions.append(dict(**meta,**r))
        for r in x["changes"]:
            examples.append(dict(**meta,**r))
    for file,rows in (("duty",duties),("causes",causes),("controls",grades),("panels",results),
                      ("folds",folds),("withheld",questions),("changes",examples)):
        if rows:
            report.output("origin_"+file+".csv",rows)


if __name__=="__main__":
    emit()
