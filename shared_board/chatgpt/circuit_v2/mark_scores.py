"""Score pane localisation at the interruption independently of the decision."""
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

LABELS=("original","body","offset")
STYLES=("clear","covered","missing","twin","foreign","inverted")


def row(r,label):
    p=r[label]
    well=r["style"] not in {"missing","twin"}
    hit=bool(p["found"] and p["place"])
    wrong=bool(p["found"] and not (well and hit))
    assert not p["marked"] or p["found"]
    assert p["size"] in (16,20,24)
    assert math.isfinite(p["strength"]) and math.isfinite(p["rival"])
    return dict(located=hit and well,reported=p["found"],wrong=wrong,exact=hit and well and p["marked"],
                accepted=p["marked"],present=well,raw_header=r["header"],
                restored=hit and well and not (r["original"]["found"] and r["original"]["place"]),
                regression=well and not hit and r["original"]["found"] and r["original"]["place"],
                new_wrong=wrong and not (r["original"]["found"] and not (well and r["original"]["place"])))


def summary(rows,seed,label,style,**details):
    selected=[r for r in rows if r["style"]==style]
    records=[row(r,label) for r in selected]
    result={k:sum(int(z[k]) for z in records) for k in records[0]}
    return dict(seed=seed,readout=label,style=style,n=len(records),**details,**result)


def grade(d,actual,origins=(23910583,23960597)):
    seed=d["seed"]
    assert not (d["os_input"] or d["updates"] or d["usd"])
    assert d["threshold"]==.96 and tuple(d["labels"])==LABELS
    assert len(actual)==64 and len(d["rows"])==2*128*len(STYLES)
    assert {(x["style"],x["slot"],x["index"]) for x in actual}=={
        (k,j,i) for k in ("endpoint","away") for j in range(4) for i in range(8)}
    detail=[]
    totals=[]
    for label in LABELS:
        for r in actual:
            detail.append(dict(seed=seed,style=r["style"],arm=r["slot"],id=r["index"],readout=label,
                       dx=r["cursor"][0],dy=r["cursor"][1],raw=r["marker"],**r[label],**row(r,label)))
        for style in ("endpoint","away"):
            totals.append(summary(actual,seed,label,style,dim=None,origin=None))
    for dim in (False,True):
        origin=origins[int(dim)]+5003*seed
        deck=[r for r in d["rows"] if r["dim"]==dim]
        assert len(deck)==128*len(STYLES) and all(r["origin"]==origin for r in deck)
        assert {(r["style"],r["id"]) for r in deck}=={(k,i) for k in STYLES for i in range(128)}
        for label in LABELS:
            for style in STYLES:
                totals.append(summary(deck,seed,label,style,dim=dim,origin=origin))
    panels=[]
    for label in LABELS:
        sides=[r for r in totals if r["readout"]==label and r["dim"] is not None]
        require=[r for r in sides if r["present"]]
        missed=sum(r["new_wrong"] for r in sides if not r["present"])
        old=[r for r in detail if r["id"]==2 and r["readout"]==label and r["style"]=="endpoint"]
        good=all(r["located"] and r["exact"] for r in old)
        # Treat each contrast/style separately. No easy views averaging out hard ones.
        pass_optics=not missed and all(r["located"]>=(.90 if r["dim"] else .99)*r["n"] for r in require)
        panels.append(dict(seed=seed,readout=label,n=sum(r["n"] for r in sides),
                 present=sum(r["present"] for r in require),located=sum(r["located"] for r in require),
                 marked=sum(r["exact"] for r in require),unwanted=sum(r["reported"] for r in sides if not r["present"]),
                 new_wrong=missed,corrected=sum(r["restored"] for r in require),
                 regression=sum(r["regression"] for r in require),diagnosed=good,
                 passes=pass_optics and good))
    return totals,detail,panels


def emit():
    totals=[]
    records=[]
    gates=[]
    for path in sorted(report.DATA.glob("v2markverified?/mark.json")):
        item=report.read(path.relative_to(report.DATA))
        assert path.parent.name=="v2markverified"+str(item["seed"])
        a,b,c=grade(item,report.read(Path(path.parent.name)/"actual.json"))
        totals.extend(a)
        records.extend(b)
        gates.extend(c)
    if totals:
        report.output("mark.csv",totals)
        report.output("mark_endpoints.csv",records)
        report.output("mark_gate.csv",gates)


if __name__=="__main__":
    emit()
