"""Compare both approved futures of the exact same drawing at its interruption."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


NAMES=("walls","roof","entry","pane1","pane2")
INDEX=(None,0,1,2,2)


def margin(hit,wanted):
    alternatives=hit["alternate"]
    correct=hit["chamfer"]
    if wanted is None or correct is None:
        assert not alternatives and not hit["closer"]
        return None,None
    assert wanted in range(4) and len(alternatives)==3
    other=[k for k in range(4) if k!=wanted]
    nearest=min(zip(alternatives,other,strict=True))
    gap=nearest[0]-correct
    assert hit["closer"]==(gap>0.)
    return gap,nearest[1]


def compare(settings,rows):
    seed=settings["seed"]
    panel=settings["panel"]
    assert len(rows)==32 and settings["study"]=="atlas"
    for j,config in enumerate(settings["layouts"]):
        u,v=rows[j],rows[j+8]
        assert u["arm"]=="change" and v["arm"]=="original"
        assert u["layout"]==v["layout"]==j and u["cut"]==v["cut"]
        assert u["endpoint"]==v["endpoint"]
        for r in (u,v):
            g=r["ink"]
            assert len(g["strokes"])==5 and g["closer"]==all(h["closer"] for h in g["strokes"][1:])
            assert r["physical"]==(g["physical"] and g["closer"])
            t=r["travel"]
            assert r["presses"]==t["raw"]
            for k,hit in enumerate(g["strokes"]):
                want=None if not k else config["parts"][INDEX[k]]
                gap,alternative=margin(hit,want)
                yield dict(seed=seed,panel=panel,history=8*panel+j,crossed=config["crossed"],
                   feature=NAMES[k],target=want,rival=alternative,arm=r["arm"],cut=r["cut"],
                   margin=gap,chamfer=hit["chamfer"],closer=hit["closer"] if k else None,
                   coverage=hit["coverage"],fine=hit["coverage1"],stray=hit["stray"],stable=hit["stable"],
                   stray1=hit["stray1"],entry=hit["start_error"],end=hit["end_error"],pixels=hit["pixels"],
                   miss=hit["miss"],valid=hit["complete"],geometric=g["physical"],attributed=g["closer"],
                   first=r["first"],prior=r["prefix"],colours=r["ink_ok"],decision=r["decision_ok"],
                   reentry=g["reentry"],resume=g["return_error"],release=r["released"],
                   unsafe=r["unsafe"],raw=t["press"],applied=t["physical"],lift=t["lift"],
                   blocked=t["blocked"],unverified=t["unverified"])


def average(rows,key):
    v=[r[key] for r in rows if r[key] is not None]
    return mean(v) if v else None


def groups(traces):
    by=defaultdict(list)
    pairs=defaultdict(dict)
    totals=defaultdict(list)
    for r in traces:
        by[(r["seed"],r["arm"],r["crossed"],r["feature"],r["target"])].append(r)
        key=(r["seed"],r["history"],r["feature"])
        assert r["arm"] not in pairs[key]
        pairs[key][r["arm"]]=r
        if r["feature"]=="roof":
            totals[(r["seed"],r["arm"])].append(r)
    detail=[]
    for (seed,arm,crossed,part,goal),batch in sorted(by.items()):
        detail.append(dict(seed=seed,arm=arm,crossed=crossed,feature=part,target=goal,n=len(batch),
             valid=sum(z["valid"] for z in batch),
             attributed=sum(bool(z["closer"]) for z in batch) if goal is not None else None,
             **{k:average(batch,k) for k in ("margin","chamfer","coverage","fine","entry","end","stray","stray1")}))
    joint=defaultdict(list)
    failures=[]
    for (s,h,feature),p in pairs.items():
        x,y=p["change"],p["original"]
        assert x["target"]==y["target"] and x["crossed"]==y["crossed"]
        if feature=="walls":
            continue
        joint[(s,feature)].append((x["closer"],y["closer"]))
        failures.extend(r for r in (x,y) if not r["closer"])
    winners=[]
    for (s,feature),out in sorted(joint.items()):
        winners.append(dict(seed=s,feature=feature,n=len(out),both=out.count((True,True)),
          only_change=out.count((True,False)),only_original=out.count((False,True)),
          neither=out.count((False,False))))
    summary=[]
    for (s,arm),out in sorted(totals.items()):
        lost={r["history"] for r in failures if r["seed"]==s and r["arm"]==arm and r["first"]=="profile"
              and r["feature"]=="roof" and r["target"]==3 and r["rival"]==2}
        summary.append(dict(seed=s,arm=arm,n=len(out),first_profile=sum(r["first"]=="profile" for r in out),
            barn_to_dome=len(lost),mean_resume=average(out,"resume"),
            **{k:sum(r[k] for r in out) for k in ("reentry","release","raw","applied","lift","blocked",
             "unverified","geometric","attributed","colours","unsafe")}))
    return dict(summary=summary,features=detail,paired=winners,misses=failures)


def emit():
    observed=[]
    for p in sorted(report.DATA.glob("v2atlasgreet?p??join/join_*.json")):
        settings=report.read(Path(p.parent.name)/"settings.json")
        assert settings["stage"]=="rehearse_greet"
        rows=report.read(p.relative_to(report.DATA))["rows"]
        observed.extend(compare(settings,rows))
    if observed:
        for label,values in groups(observed).items():
            report.output("contour_"+label+".csv",values)


if __name__=="__main__":
    emit()
