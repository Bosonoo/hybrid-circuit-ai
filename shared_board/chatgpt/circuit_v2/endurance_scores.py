"""Reconstruct paced accuracy from complete 125-frame episodes only."""
import math
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def tally(rows):
    first=rows[0]["i"]
    assert all(d["i"]==first+i and d["low"]==(d["i"]%4==1) for i,d in enumerate(rows))
    assert all(d["time_ms"]["n"]==125 and math.isfinite(d["hold"]) for d in rows)
    return dict(begin=first,episodes=len(rows),ticks=125*len(rows),
        hits=sum(z["hit"] for z in rows),quiet=sum(z["quiet"] for z in rows if z["i"]>0),
        earlier=sum(z["i"]>0 for z in rows),faint=sum(z["low"] for z in rows),
        faint_hits=sum(z["low"] and z["hit"] for z in rows),
        hold=statistics.median(z["hold"] for z in rows),
        missed=sum(z["time_ms"]["missed"] for z in rows),
        over40=sum(z["time_ms"]["over40"] for z in rows),
        worst=max(z["time_ms"]["worst"] for z in rows))


def emit():
    parts=[]
    outcomes=[]
    for file in sorted(report.DATA.glob("v2paced*/timing.json")):
        root=Path(file.parent.name)
        m=report.read(root/"settings.json")
        assert m["pace"] and not m["os_input"] and not m["usd"]
        proof=report.read(root/"build.json")
        record=report.read(root/"timing.json")
        steps=report.read(root/"progress.jsonl",True)
        assert len(steps)*125==m["ticks"]
        common=dict(run=root.name,**report.subset(m,"checkpoint digest ticks seed trial_seed load mode"),
                    **report.subset(proof,"setup input_bytes state_bytes"))
        total=tally(steps)
        assert total["begin"]==0
        assert all(total[k]==record[k] for k in ("hits","quiet"))
        assert all(total[k]==record["host"][k] for k in ("missed","over40","worst"))
        pc=lambda seq:100*sum(q["hit"] for q in seq)/len(seq)
        assert record["first"]==pc(steps[:120]) and record["last"]==pc(steps[-120:])
        assert record["drift"]==record["first"]-record["last"]
        assert record["endurance"]==(len(steps)==5760)
        for k in range(0,len(steps),120):
            parts.append(dict(run=root.name,minute=k//24,**tally(steps[k:k+120])))
        for kind in ("host","including_render","including_wakeup"):
            timing=record[kind]
            assert timing["n"]==total["ticks"] and 0<=timing["over40"]<=timing["missed"]<=total["ticks"]
            assert timing["median"]<=timing["p95"]<=timing["p99"]<=timing["worst"]
            eligibility=m["load"]=="isolated" and record["endurance"] and record["elapsed"]>=14399.9
            outcomes.append(dict(**common,scope=kind,eligible=eligibility,
                **report.subset(record,"first last drift attempts elapsed hits quiet"),
                **report.subset(total,"earlier faint faint_hits hold"),**timing,
                within=eligibility and timing["p95"]<=20. and timing["p99"]<=40. and
                       record["drift"]<=3. and not record["attempts"]))
    if outcomes:
        report.output("paced_summary.csv",outcomes)
        report.output("paced_intervals.csv",parts)


if __name__=="__main__":
    emit()
