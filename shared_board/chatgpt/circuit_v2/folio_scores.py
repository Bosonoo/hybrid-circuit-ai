"""FOLIO uses exactly one set of weights. Recompute its retained scores by hash."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from accord_scores import data,households
from folio_origin import practice
from signet_scores import details,summarize


def verify(root):
    m=data(root,"folio")
    dock,line=practice(m,lambda pt,key:report.read(Path(pt).parent/key))
    assert m["steps"]==m["added"]==0 and not (m["os_input"] or m["usd"])
    assert dock["sha256"]==m["dock_sha"]
    assert data(Path(line["checkpoint"]).parent,"practice")["sha256"]==line["teacher"]
    p=Path(m["checkpoint_parent"]).parent
    ref=data(p,"signet")
    assert ref["dialogue"]==m["dialogue"] and len(m["dialogue"])==4
    old=data(p,"fixture")
    tests=data(root,"fixture")
    assert len(old)==len(tests)==12
    for a,b in zip(tests,old,strict=True):
        assert a["i"]==b["i"] and a["wanted"]==b["wanted"]
        assert a["parent"]==b["said"]==a["said"] and not a["loss"]
    return dict(run=root,seed=m["seed"],sha256=m["sha256"],parent=m["signet"],roundtrip=m["source"],
                dock=dock["sha256"],labels=line["teacher"],neutral=max(m["neutral"]),weight=m["weight_gap"],
                trace=m["trace_gap"],coefficients=m["dimensions"]["additions"],state=sum(m["dimensions"]["state"].values()),
                old=sum(x["said"]==x["wanted"] for x in tests),lost=sum(x["loss"] for x in tests))


def emit():
    records={}
    for path in sorted(report.DATA.glob("v2folio[123]/complete.json")):
        r=verify(path.parent.name)
        records[r["sha256"]]=r
    totals=[]
    trials=[]
    checks=[]
    for path in sorted(report.DATA.glob("v2folioset*/signet_exam.json")):
        name=path.parent.name
        meta=data(name,"signet_exam")
        assert meta["method"]=="folio" and not (meta["updates"] or meta["usd"] or meta["os_input"])
        entry=records[meta["sha256"]]
        assert entry["roundtrip"]==meta["parent"] and entry["seed"]==meta["seed"]
        other=f'v2signetset{entry["seed"]}'+meta["task"]
        prior=None
        if (report.DATA/other/"signet_exam.json").is_file():
            prior=data(other,"signet_exam")
            assert prior["proof"]==meta["proof"] and prior["sha256"]==entry["parent"]
        if meta["task"]=="six":
            lines=list(households(name,meta))
            if prior:
                assert lines==list(households(other,prior))
            checks.extend(dict(run=name,seed=meta["seed"],sha256=meta["sha256"],**v) for v in lines)
        else:
            rows=details(name,meta)
            ref=details(other,prior) if prior else None
            if ref:
                for a,b in zip(rows,ref,strict=True):
                    assert a==dict(b,run=name,method="folio")
            trials.extend(rows)
            totals.extend(dict(run=name,**row) for row in summarize(meta,rows,ref))
    for path in sorted(report.DATA.glob("v2folioset*/replay.json")):
        x=data(path.parent.name,"replay")
        assert x["method"]=="folio"
        cut=data(x["previous"],"cut")
        assert cut["source"]==x["sha256"] and x["sha"]==cut["sha256"]
        assert cut["n"]==48 and cut["received"]==6 and cut["ticks"]==x["ticks"]==10
        assert x["passed"]==(x["gap"]==0. and x["exact"] and x["trajectories"]==cut["matched"]==48)
        records[x["sha256"]].update(matched=cut["matched"],gap=x["gap"],replay=x["passed"])
    for name,rows in (("check",list(records.values())),("six",checks),("dialogue",trials),("totals",totals)):
        if rows:
            report.output("folio_"+name+".csv",rows)


if __name__=="__main__":
    emit()
