"""Recount pressure, phase and false-lift measurements from the saved cases."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    rows=[]
    for p in sorted(report.DATA.glob("v2land*/land.json")):
        r=report.read(p.relative_to(report.DATA))
        assert r["verified"] and r["neutral"]==0 and r["added"]==2080
        assert r["steps"]==r["usd"]==0 and not r["os_input"]
        base=dict(run=p.parent.name,**report.subset(r,
              "seed checkpoint sha256 checkpoint_parent source method ridge added norm max thresholds"))
        passed=True
        for part,item in r["scores"].items():
            assert item["zeroed_matches"]
            parent,new=item["before"],item["after"]
            ok=(new["early"]<=2 and new["right"]>parent["right"] and new["phase_error_mean"]<=.01)
            assert ok==item["passed"]
            if part!="practice":
                passed=passed and ok
            for side in ("before","after"):
                v=item[side]
                assert v["cases"]==v["right"]+v["early"]+v["late"]
                assert v["cases"]==(23040 if part=="practice" else 2560)
                rows.append(dict(**base,arm=side,comparison=ok,**v))
        assert passed==r["thresholds"]
    if rows:
        report.output("land_contacts.csv",rows)


if __name__=="__main__":
    emit()
