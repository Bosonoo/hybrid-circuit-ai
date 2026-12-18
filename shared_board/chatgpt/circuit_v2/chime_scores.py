"""Independent recount from the per-history first crossings and integer answers."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def count(rows):
    n=len(rows)
    assert [r["index"] for r in rows]==list(range(72))
    order=ties=together=exact=0
    totals={k:0 for k in ("a_exact","a_within","a_miss","b_exact","b_within","b_miss",
               "add","count","distance","familiar","short","long","beyond")}
    for r in rows:
        goals=[s+200*v for s,v in zip(r["start"],r["digits"],strict=True)]
        assert r["deadlines"]==goals and len(goals)==2 and min(r["start"])==0
        a,b=r["first"]
        for j,key in enumerate(("a","b")):
            t=r["first"][j]
            diff=None if t is None else t-goals[j]
            assert diff==r["offsets"][j] and (t is None or r["start"][j]<=t<=3000)
            totals[key+"_exact"]+=int(diff==0)
            totals[key+"_within"]+=int(diff is not None and abs(diff)<=20)
            totals[key+"_miss"]+=int(t is None)
        together+=int(all(x is not None and abs(x)<=20 for x in r["offsets"]))
        exact+=int(r["first"]==goals)
        tied=goals[0]==goals[1]
        ordered=(a is not None and b is not None and
                 ((a>b)-(a<b))==((goals[0]>goals[1])-(goals[0]<goals[1])))
        assert tied==r["tie"] and ordered==r["ordered"]
        order+=int(not tied and ordered)
        ties+=tied
        assert r["target"][0]==sum(r["digits"])
        for i,k in enumerate(("add","count","distance")):
            hit=r["guess"][i]==r["target"][i]
            assert r[k]==hit
            totals[k]+=hit
        for k in ("familiar","short","long","beyond"):
            totals[k]+=r[k]
    totals.update(n=n,distinct=n-ties,ordered=order,both=together,both_exact=exact)
    gate=(10*totals["familiar"]>=9*totals["short"] and 5*totals["long"]>=4*totals["beyond"]
           and 20*order>=19*(n-ties) and 20*min(totals["a_within"],totals["b_within"])>=17*n
           and 10*min(totals["add"],totals["count"],totals["distance"])>=9*n)
    totals.update(passed=gate,complete=gate and 5*together>=4*n)
    return totals


def read(run,worlds):
    d=report.read(run/"chime.json")
    cfg=report.read(run/"settings.json")
    fit=report.read(run/"fitted.json")
    assert all(cfg[k]==d[k] for k in cfg if k not in ("at","sources"))
    assert not any(d[k] for k in ("steps","usd","os_input","previous"))
    assert d["seed"] in (1,2,3) and d["device"]=="cpu"
    assert d["width"]==24 and d["n"]==32 and d["ticks"]==121
    assert len(fit["history"])==d["batches"]==600 and len(set(fit["history"]))==600
    assert fit["proof"]==hashlib.sha256(json.dumps(fit["history"],sort_keys=True).encode()).hexdigest()
    for method,old in d["origins"].items():
        model=report.read(Path(old["checkpoint"]).parent/"beat.json")
        assert all(model[k]==z for k,z in old.items())
        assert model["practice_proof"]==fit["proof"] and d["seed"]==model["seed"] and model["mixed"]
        assert model["arm"]==method.removeprefix("learn_") and not model.get("impulse")
    panels={(p["group"],p["clock"],p["arm"]):p for p in d["panels"]}
    assert len(panels)==len(d["panels"])==3*5*9
    counts=[]
    failures=[]
    for family in d["groups"]:
        for schedule in d["schedules"]:
            data=report.read(run/f"trials_{family}_{schedule}.json")
            assert data["group"]==family and data["clock"]==schedule and data["n"]==72
            assert worlds.setdefault((family,schedule),data["world"])==data["world"]
            assert [a["arm"] for a in data["runs"]]==d["arms"]
            cases=None
            for arm in data["runs"]:
                label=arm["arm"]
                ids=[(z["digits"],z["start"],z["target"]) for z in arm["rows"]]
                assert len({(tuple(x),tuple(y)) for x,y,_ in ids})==72
                assert all((max(x)>9)==(family=="extended") for x,y,_ in ids)
                assert all((y[0]>y[1])==(family=="reversed") for x,y,_ in ids)
                assert cases is None or ids==cases
                cases=ids
                calc=count(arm["rows"])
                rec=panels[family,schedule,label]
                assert rec["world"]==data["world"] and all(arm["scores"][k]==v==rec[k] for k,v in calc.items())
                assert abs(statistics.mean(r["mae"] for r in arm["rows"])-rec["mae"])<1.e-7
                counts.append(dict(**rec,ticks=data["ticks"],seconds=arm["seconds"]))
                miss=next((x for x in arm["rows"] if
                      any(k is None or abs(k)>20 for k in x["offsets"]) or x["guess"]!=x["target"]),None)
                if miss:
                    failures.append(dict(group=family,clock=schedule,arm=label,**miss))
    return d,fit,counts,failures


def emit():
    panels=[]
    penalty=[]
    controls=[]
    faults=[]
    results=[]
    worlds={}
    recovered={}
    for replay in sorted(report.DATA.glob("v2chimeagain*/replay.json")):
        row=report.read(replay.relative_to(report.DATA))
        prior=report.read(Path(row["parent"])/"chime.json")
        assert prior["sha256"]==row["sha256"] and prior["seed"]==row["seed"]
        assert [x["method"] for x in row["replay"]]==prior["arms"]
        for v in row["replay"]:
            assert v["ticks"]==10 and v["continuations"]==72
            assert v["success"]==(v["decisions"] and v["delta"]==0.)
            recovered[row["sha256"],v["method"]]=v["success"]
    for p in sorted(report.DATA.glob("v2chime*/chime.json")):
        run=Path(p.parent.name)
        d,fit,rows,fail=read(run,worlds)
        revised=bool(d.get("boundary"))
        key=dict(run=str(run),seed=d["seed"],sha256=d["sha256"],revised=revised)
        if revised:
            control=report.read(Path(d["compare"])/"chime.json")
            assert control["seed"]==d["seed"] and control["origins"]==d["origins"]
            for a,z in zip(rows,control["panels"],strict=True):
                assert all(a[k]==z[k] for k in ("group","clock","arm","world","add","count",
                         "distance","familiar","long","mae"))
        panels.extend(dict(**key,**x) for x in rows)
        faults.extend(dict(**key,**v) for v in fail)
        for arm in d["arms"]:
            scores=dict(fit["arms"][arm])
            if revised:
                notes=scores.pop("boundary")
                assert len(notes)==2
                for i,b in enumerate(notes):
                    assert b["weight"]==9 and b["margin"]==.0025 and b["after"]<=b["before"]+1.e-12
                    penalty.append(dict(**key,arm=arm,timer=i,**b))
            assert scores["coefficients"]==150 and scores["states"]==24
            old=d["origins"].get(arm,{})
            done=recovered.get((d["sha256"],arm))
            controls.append(dict(**key,arm=arm,history=fit["proof"],replay=done,
                         old_seconds=old.get("seconds"),old_hash=old.get("sha256"),**scores))
            for group in d["groups"]:
                subset=[z for z in rows if z["arm"]==arm and z["group"]==group]
                assert len(subset)==5
                keys=("n","familiar","short","long","beyond","distinct","ordered","a_exact","a_within",
                    "a_miss","b_exact","b_within","b_miss","both","both_exact","add","count","distance","complete")
                totals={k:sum(z[k] for z in subset) for k in keys}
                results.append(dict(**key,arm=arm,group=group,**totals,replay=done))
    for label,table in (("boundary",penalty),("panels",panels),("fit",controls),("summary",results),("errors",faults)):
        if table:
            report.output("chime_"+label+".csv",table)


if __name__=="__main__":
    emit()
