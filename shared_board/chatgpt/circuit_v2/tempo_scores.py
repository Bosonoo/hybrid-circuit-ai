"""Deterministic counts of the generated proposals. No network is loaded."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def valid(rows):
    assert len(rows) in (72,128)
    n=len(rows)
    a=b=both=exact=nearest=ordered=distinct=0
    duration=[]
    for i,x in enumerate(rows):
        assert i==x["i"]
        duration.append(tuple(x["duration"]))
        due=[v+t for v,t in zip(x["duration"],x["start"],strict=True)]
        assert due==x["due"]
        times=x["first"]
        errors=[None if t is None else t-y for t,y in zip(times,due,strict=True)]
        assert errors==x["offset"]
        within=[v is not None and abs(v)<=20 for v in errors]
        both+=int(all(within))
        a+=int(within[0])
        b+=int(within[1])
        exact+=int(errors==[0,0])
        nearest+=int(all(e is not None and abs(e)==m for e,m in zip(errors,x["nearest"],strict=True)))
        if due[0]!=due[1]:
            distinct+=1
            ordered+=int(None not in times and (times[1]-times[0])*(due[1]-due[0])>0)
    if n==128:
        assert len(set(duration))==n
    return dict(n=n,a_within=a,b_within=b,both=both,exact=exact,closest=nearest,ordered=ordered,
       distinct=distinct,early=sum(any(x["precue"]) for x in rows),early_contacts=sum(sum(x["precue"]) for x in rows),
       reversals=sum(any(x["reversal"]) for x in rows),backsteps=sum(sum(x["reversal"]) for x in rows),
       count=sum(x["guess"][0]==x["gold"][0] for x in rows),
       distance=sum(x["guess"][1]==x["gold"][1] for x in rows))


def audit(run):
    meta=report.read(run/"tempo.json")
    seed=meta["seed"]
    scores=report.read(run/"fit.json")
    assert scores["proof"]==meta["proof"]==hashlib.sha256(json.dumps(scores["history"],sort_keys=True).encode()).hexdigest()
    assert meta["batches"]==600 and len(scores["history"])==600 and meta["fresh"]==21290009
    controls=[]
    details={}
    repeat=report.DATA/f"v2tempoagain{seed}/replay.json"
    if repeat.exists():
        earlier=report.read(repeat.relative_to(report.DATA))
        assert earlier["sha256"]==meta["sha256"] and earlier["seed"]==seed
        for it in earlier["items"]:
            assert it["ticks"]==10 and it["n"]==128
            details[it["arm"]]=it["max_error"]
        assert set(details)==set(meta["arms"])
    for k in meta["arms"]:
        a=meta["parents"].get(k)
        if a is not None:
            ctl=Path(a["checkpoint"]).parent
            assert a==report.read(ctl/"control.json")
            assert a["proof"]==meta["proof"] and a["parameters"]==2526 and a["seed"]==seed
            check=report.read(ctl/"replay.json")
            assert check["gap"]==0. and check["last"]==310 and check["first"]==301
        fit=scores["fitted"][k]
        assert fit["readout"]==150
        controls.append(dict(run=run.name,seed=seed,arm=k,sha256=meta["sha256"],proof=meta["proof"],
                 state_width=24,fit_seconds=fit["seconds"],readout=fit["readout"],learned_before=fit["trained"],
                 saturated=fit["clipping"],adam_seconds=a["seconds"] if a else None,
                 adam_steps=600 if a else 0,adam_error=a["gap"] if a else None,replay=details.get(k)))
    index={(z["track"],z["group"],z["clock"],z["arm"]):z for z in meta["panels"]}
    assert len(index)==len(meta["panels"])==460
    panels=[]
    demos=[]
    for track,group,clock in sorted({key[:3] for key in index}):
        raw=report.read(run/f"{track}_{group}_{clock}.json")
        assert len(raw["arms"])==10
        for entry in raw["arms"]:
            arm=entry["arm"]
            m=index[track,group,clock,arm]
            assert m["world"]==raw["world"]
            rows=entry["rows"]
            assert all(m[k]==v for k,v in valid(rows).items())
            passed=(m["both"]>=.8*m["n"] and min(m["a_within"],m["b_within"])>=.85*m["n"] and
                   m["ordered"]>=.95*m["distinct"] and min(m["count"],m["distance"])>=.9*m["n"])
            if track=="chime":
                passed=passed and m["add"]>=.9*m["n"] and m["familiar"]>=.9*m["short"] and m["long"]>=.8*m["beyond"]
            assert bool(passed)==m["passed"]
            panels.append(dict(run=run.name,seed=seed,**m))
            if arm in ("charge","compensated") and not passed:
                example=next((x for x in rows if any(e is None or abs(e)>20 for e in x["offset"])
                               or x["guess"]!=x["gold"]),None)
                if example:
                    demos.append(dict(run=run.name,seed=seed,track=track,group=group,clock=clock,
                                    arm=arm,**example))
    return panels,controls,demos


def emit():
    panels=[]
    controls=[]
    examples=[]
    totals=[]
    for p in sorted(report.DATA.glob("v2*/tempo.json")):
        detail,fit,faults=audit(Path(p.parent.name))
        panels.extend(detail)
        controls.extend(fit)
        examples.extend(faults)
        groups=defaultdict(list)
        for r in detail:
            groups[r["track"],r["group"],r["arm"]].append(r)
        for (track,group,arm),items in groups.items():
            facts={k:sum(q[k] for q in items) for k in ("n","a_within","b_within","both","exact","closest",
                "ordered","distinct","count","distance","early","reversals","passed","strict")}
            totals.append(dict(run=p.parent.name,seed=items[0]["seed"],arm=arm,track=track,group=group,
                               panels=len(items),**facts))
    if panels:
        report.output("tempo_panels.csv",panels)
        report.output("tempo_summary.csv",totals)
        report.output("tempo_training.csv",controls)
        report.output("tempo_misses.csv",examples)
        print(len(panels),"panels recounted")


if __name__=="__main__":
    emit()
