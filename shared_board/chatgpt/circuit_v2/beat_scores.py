"""Recount competing interval strategies from measurements without loading weights."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report


def verify(panel):
    x=panel["summary"]
    items=panel["records"]
    n=len(items)
    assert x["n"]==n and n>0 and panel["gap"]<=1.e-6
    for k in ("familiar","long","short","beyond","count","add","distance"):
        assert x[k]==sum(r[k] for r in items)
    assert x["distinct"]==sum(not r["tie"] for r in items)
    assert x["ordered"]==sum(r["ordered"] and not r["tie"] for r in items)
    both=0
    for r in items:
        assert [s+200*t for s,t in zip(r["start"],r["digits"],strict=True)]==r["deadlines"]
        assert (r["digits"][0]+2*r["digits"][1])%4==0
        assert r["offsets"]==[None if a is None else a-b for a,b in zip(r["first"],r["deadlines"],strict=True)]
        assert [r["add"],r["count"],r["distance"]]==[a==b for a,b in zip(r["guess"],r["target"],strict=True)]
        both+=all(v is not None and abs(v)<=20 for v in r["offsets"])
    assert both==x["both"]
    for k,lab in enumerate(("a","b")):
        t=[r["offsets"][k] for r in items]
        assert x[lab+"_exact"]==t.count(0) and x[lab+"_miss"]==t.count(None)
        assert x[lab+"_within"]==sum(v is not None and abs(v)<=20 for v in t)
    assert x["passed"]==(x["familiar"]>=.9*x["short"] and x["long"]>=.8*x["beyond"]
          and x["ordered"]>=.95*x["distinct"] and min(x["a_within"],x["b_within"])>=.85*n
          and min(x["add"],x["count"],x["distance"])>=.9*n)
    return x


def emit():
    init={}
    stimuli={}
    practice={}
    fits=[]
    panels=[]
    primary={}
    for p in sorted(report.DATA.glob("v2beat*/beat.json")):
        f=p.parent
        result=report.read(p.relative_to(report.DATA))
        assert result["parameters"]==2526 and result["steps"]==600
        assert not result["os_input"] and not result["usd"]
        if result["resume"]:
            assert result["full_restart"]==0.
            continue
        s=result["seed"]
        m=result["mixed"]
        revision=bool(result.get("impulse",False))
        assert init.setdefault(s,result["start"])==result["start"]
        assert practice.setdefault((s,m),result["practice_proof"])==result["practice_proof"]
        replay=report.read(Path(f.name)/"replay.json")
        assert replay==result["proof"] and replay["history"] and replay["gap"]==0.
        trajectory=report.read(Path(f.name)/"history.jsonl",lines=True)
        assert [t["step"] for t in trajectory]==list(range(1,601))
        digest=hashlib.sha256(json.dumps([r["stimulus"] for r in trajectory],sort_keys=True).encode()).hexdigest()
        assert result["practice_proof"]==digest
        meta=dict(run=f.name,impulse=revision,**report.subset(result,"seed arm mixed checkpoint sha256"))
        fits.append(dict(**meta,**report.subset(result,
                "parameters n t steps lr clip width start digest practice_proof first last elapsed seconds passed"),
                replay=replay["gap"]))
        main=[]
        for label in ("before","after"):
            scores=report.read(Path(f.name)/(label+".json"))
            assert len(scores)==(10 if label=="before" else 20)
            for p0 in scores:
                key=p0["schedule"],p0["reverse"]
                assert stimuli.setdefault(key,p0["stimulus"])==p0["stimulus"]
                x=verify(p0)
                panels.append(dict(**meta,when=label,**report.subset(p0,"schedule reverse clamp ticks gap stimulus"),**x))
                if label=="after" and not p0["clamp"] and not p0["reverse"]:
                    main.append(x)
        assert len(main)==5 and result["passed"]==all(t["passed"] for t in main)
        key=(m,s,result["arm"],revision)
        assert key not in primary
        primary[key]=dict(**meta,**{k:sum(r[k] for r in main)
                      for k in ("n","a_within","b_within","both","a_exact","b_exact","familiar","short",
                       "long","beyond","ordered","distinct","add","count","distance")},
                       passed=result["passed"])
    if fits:
        report.output("beat_fits.csv",fits)
        report.output("beat_panels.csv",panels)
        report.output("beat_totals.csv",list(primary.values()))


if __name__=="__main__":
    emit()
