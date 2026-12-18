"""Check event times and reconstruct the frozen diagnostic scores."""
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report


def emit():
    table=[]
    detail=[]
    events=[]
    for file in sorted(report.DATA.glob("v2interval*/interval.json")):
        x=report.read(file.relative_to(report.DATA))
        assert x["learned"]==405 and x["direct"] and not any(x[k] for k in ("os_input","usd","updates"))
        assert len(x["proofs"])==5 and len(x["rows"])==30
        by={r["schedule"]:r for r in x["proofs"]}
        assert len(by)==5 and all(p["restart"]==p["drift"]==0 and p["neutral"]<=1.e-6 for p in by.values())
        keys=set()
        for row in x["rows"]:
            who=report.subset(row,"schedule cue mode")
            assert tuple(who.values()) not in keys
            keys.add(tuple(who.values()))
            meta=dict(run=file.parent.name,**report.subset(x,"checkpoint seed digest learned ridge magnitude seconds improvement"),
                      screen=x["passed"],**who)
            v=row["estimates"]
            assert len(v)==30 and len(row["crossings"])==9
            hits=[]
            for i,t in enumerate(v,1):
                hit=math.floor(t*.01+.5)==i
                hits.append(hit)
                detail.append(dict(**meta,ms=100*i,predicted=t,rounded_ok=hit))
            assert row["familiar"]==sum(hits[:20]) and row["long"]==sum(hits[20:])
            gaps=[]
            for i,t in enumerate(row["crossings"],1):
                e=t-i*200 if t is not None else None
                gaps.append(e)
                events.append(dict(**meta,deadline=i*200,ms=t,error=e))
            assert row["exact"]==gaps.count(0) and row["never"]==gaps.count(None)
            assert row["within"]==sum(v is not None and abs(v)<=20 for v in gaps)
            assert row["passed"]==((row["familiar"]>=18 and row["long"]>=8 and row["within"]>=8)
                                      if row["cue"]=="s" else row["familiar"]>=15)
            table.append(dict(**meta,**report.subset(by[row["schedule"]],"frames minimum maximum neutral restart drift"),
                           **report.subset(row,"familiar long mae late_mae exact within never falls passed")))
        assert x["passed"]==(x["improvement"]>0 and all(r["passed"] for r in x["rows"] if r["mode"]=="physical"))
    for key,rows in (("panels",table),("estimates",detail),("crossings",events)):
        if rows:
            report.output("interval_"+key+".csv",rows)


if __name__=="__main__":
    emit()
