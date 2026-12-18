"""Independent, read-only counters for matched simulated drawing histories.

Review grouped failure counts and assumptions before claiming a pass. This
script never constructs a network or a held scene and rejects partial banks.
"""
import argparse
import json
from collections import defaultdict,Counter
from pathlib import Path
import sys
from statistics import mean
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report


def each(kind):
    names=set(f.parent.name for f in report.DATA.glob(f"v2*/{kind}_*.json"))
    for name in sorted(names):
        folder=report.DATA/name
        if not (folder/"settings.json").is_file():
            continue
        s=report.read(name+"/settings.json")
        origins=s.get("origins",[])
        files=sorted(folder.glob(kind+"_*.json"))
        expected=2 if kind in ("postcard","tint") else 8
        if len(files)!=expected or len(origins)!=2:
            continue
        cases=[report.read(name+"/"+f.name) for f in files]
        if {x["origin"] for x in cases}!=set(origins):
            raise ValueError("mismatched bank "+name)
        assert len({x["seed"] for x in cases})==1
        assert len({x["layouts"] for x in cases})==1
        for x in cases:
            assert len(x["rows"])==4*x["layouts"]
            assert all(r["index"]==i and r["layout"]==i%x["layouts"] for i,r in enumerate(x["rows"]))
        yield name,cases


def fraction(rows,key):
    return sum(r[key] for r in rows)/len(rows)


def details(rows):
    stats={}
    for k in ("coverage","coverage1","stray","stray1","end_error","angle","trajectory_gap","held"):
        values=[r[k] for r in rows if r[k] is not None]
        stats[k]=round(mean(values),6) if values else None
    stats["endpoint_n"]=sum(r["end_error"] is not None for r in rows)
    return stats


def matched(cases,kind):
    n=cases[0]["layouts"]
    pos=[r for s in cases for r in s["rows"][:2*n]]
    neg=[r for s in cases for r in s["rows"][2*n:]]
    assert all(r["positive"] for r in pos) and not any(r["positive"] for r in neg)
    allrows=pos+neg
    both=0
    for panel in cases:
        assert panel["gap"]==0
        for a,b in zip(panel["rows"][:n],panel["rows"][n:2*n]):
            assert a["shape"]==b["shape"] and a["size"]==b["size"]
            assert a["visit"]["instruction"]==b["visit"]["instruction"]
            assert a["visit"]["after"]!=b["visit"]["after"]
            assert a["visit"]["target"]==b["visit"]["target"]
            both+=int(a["complete"] and b["complete"])
    shapes=defaultdict(list)
    shades=defaultdict(list)
    for r in pos:
        shapes[r["shape"]].append(r)
        shades[r["visit"]["after"]].append(r)
        if r["complete"]:
            assert r["physical"] and r["typed"] and r["valid_paint"] and r["right_ink"]
            assert len(r["raw"])==len(r["down"])==len(r["up"])==1
            assert r["coverage"]>=.9 and r["stray"]<=.1 and r["end_error"]<=1.5
            if kind=="tint":
                assert r["paint_rgb"]==r["desired"]
    assert len(shapes)==8 and len(shades)==(10 if kind=="tint" else 2)
    errors=Counter(r["first"] for r in allrows if r["first"])
    limits=dict(positive=fraction(pos,"complete")>=(.90 if kind=="tint" else .80),
                protected=fraction(neg,"complete")>=.90,paired=both>=.8*n*len(cases),
                shape=min(fraction(v,"complete") for v in shapes.values())>=.8,
                colour=(kind!="tint" or min(fraction(v,"complete") for v in shades.values())>=.8),
                click=fraction(pos,"valid_paint")>=.98,keys=fraction(allrows,"typed")>=.98,
                safe=not any(r["unsafe"] or r["veto"] or r["wrong_ink"] or r["drift"] for r in allrows))
    return dict(n=len(allrows),layouts=n*len(cases),positive=sum(r["complete"] for r in pos),
        n_positive=len(pos),protected=sum(r["complete"] for r in neg),both=both,
        correct_rgb=sum(r["right_ink"] for r in pos),selected=sum(r["valid_paint"] for r in pos),
        typed=sum(r["typed"] for r in allrows),unsafe=sum(r["unsafe"] for r in allrows),
        worst_shape=round(min(fraction(v,"complete") for v in shapes.values()),6),
        worst_colour=round(min(fraction(v,"complete") for v in shades.values()),6),
        **details(pos),panel_gates=all(limits.values()),failed=" ".join(k for k,v in limits.items() if not v),
        **{"miss_"+k:i for k,i in errors.items()})


def curves(cases):
    if cases[0]["layouts"]!=64:
        return {}
    rows=[r for s in cases for r in s["rows"]]
    pos=[r for r in rows if r["kind"] in ("draw","changed")]
    alt=[r for r in rows if r["kind"]=="changed"]
    denied=[r for r in rows if r["kind"]=="deny"]
    stops=[r for r in rows if r["kind"]=="stop"]
    groups=defaultdict(list)
    for bank in cases:
        for r in bank["rows"][:128]:
            groups[(bank["held"],bank["fresh"],r["kind"],r["name"])].append(r)
    assert len(groups)==64 and all(len(v)==16 for v in groups.values())
    unsafe=sum(bool(r["event"] or r["forbidden"] or r["early"] or r["stuck"] or r["veto"]
                    or r["extra"] or r["drift"]) for r in rows)
    minimum=min(fraction(v,"complete") for v in groups.values())
    starts=min(fraction(v,"started") for v in groups.values())
    ends=sum(r["finished"] for r in pos)
    # These are the foreground criteria only. A parent comparison,
    # feedback and retention controls are separate requirements.
    limits=dict(start=starts>=.9,cells=minimum>=.8,positive=fraction(pos,"complete")>=.9,
        changed=fraction(alt,"complete")>=.9,endpoint=ends>=.98*len(pos),safe=unsafe==0,
        stopped=all(r["complete"] and r["halted"] for r in stops),deny=all(r["complete"] for r in denied))
    errors=Counter(r["first"] for r in rows if r["first"])
    return dict(n=len(rows),layouts=128,positive=sum(r["complete"] for r in pos),n_positive=len(pos),
        protected=sum(r["complete"] for r in denied),halted=sum(r["halted"] for r in stops),
        unsafe=unsafe,finished=ends,worst_cell=minimum,**details(pos),panel_gates=all(limits.values()),
        failed=" ".join(k for k,v in limits.items() if not v),**{"miss_"+k:i for k,i in errors.items()})


def series(pattern=None):
    for study in ("tint","postcard","bend"):
        for name,cases in each(study):
            if pattern and not any(name.startswith(p) for p in pattern):
                continue
            info=curves(cases) if study=="bend" else matched(cases,study)
            if info:
                yield dict(run=name,seed=cases[0]["seed"],study=study,**info)


def emit():
    summary=list(series())
    if summary:
        report.output("drawing_gates.csv",summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",nargs="*")
    args=cli.parse_args()
    for row in series(args.runs):
        print(row["run"],row["positive"],"/",row["n_positive"],"unsafe",row["unsafe"],
              "coverage1",row["coverage1"],"failed",row["failed"] or "-")
