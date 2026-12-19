"""Independent positioning and downstream reading scores. No weights or decisions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mark_scores as measure
import report


def verdict(totals,detail,panels):
    of_interest=[r for r in totals if r["readout"]=="body" and r["dim"] is not None]
    assert len(of_interest)==12
    fallback=[r for r in totals if r["readout"]=="offset" and r["dim"] and r["style"]=="covered"]
    found=[r for r in of_interest if r["dim"] and r["style"]=="covered"]
    assert len(found)==len(fallback)==1 and found[0]["n"]==fallback[0]["n"]==128
    improvement=found[0]["located"]-fallback[0]["located"]
    decision=[r for r in panels if r["readout"]=="body"][0]
    actual=[r for r in detail if r["readout"]=="body" and r["style"]=="endpoint"]
    assert len(actual)==32
    errors=sum(not r["exact"] for r in actual)
    worst=min(r["located"] for r in of_interest if r["present"])
    gap=decision["located"]-decision["marked"]
    select=(decision["passes"] and not any((decision["unwanted"],decision["regression"],errors))
            and improvement>=64)
    return dict(ordinary_min=min(r["located"] for r in of_interest if not r["dim"] and r["present"]),
            faint_min=min(r["located"] for r in of_interest if r["dim"] and r["present"]),worst=worst,
            covered=found[0]["located"],offset=fallback[0]["located"],improvement=improvement,
            covered_header=found[0]["exact"],header_loss=gap,
            unwanted=decision["unwanted"],losses=decision["regression"],endpoint_errors=errors,
            tests=len(of_interest),optical=select,perfect_header=not gap and select)


def emit():
    gates=[]
    tallies=[]
    marks=[]
    for path in sorted(report.DATA.glob("v2marknear?/done.json")):
        base=Path(path.parent.name)
        d=report.read(base/"done.json")
        assert d["matched"] and base.name==f'v2marknear{d["seed"]}'
        actual=report.read(base/"actual.json")
        for name,origins in (("original",(23910583,23960597)),("fresh",(23990599,24040609))):
            rows=report.read(base/(name+".json"))
            assert all(d[k]==rows[k] for k in ("seed","sha256","device"))
            assert tuple(rows["origins"])==origins
            totals,detail,panels=measure.grade(rows,actual,origins)
            gates.append(dict(seed=d["seed"],deck=name,**verdict(totals,detail,panels)))
            tallies.extend(dict(deck=name,**r) for r in panels)
            marks.extend(dict(deck=name,**r) for r in totals if r["dim"] is not None)
    if marks:
        report.output("mark_near.csv",marks)
        report.output("mark_near_totals.csv",tallies)
        report.output("mark_near_gate.csv",gates)


if __name__=="__main__":
    emit()
