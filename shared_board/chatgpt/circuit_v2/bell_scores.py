"""Recover timing, applied actions, first errors and independent motor outcomes."""
from collections import defaultdict
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bell_grade import grade,summary
import report


def read(root,name):
    return report.read(Path(root)/(name+".json"))


def verify(row,case):
    assert row["kind"] in ("empty","cold","later","relocated")
    lengths=[len(x) for x in (row["time"],row["cursor"])]
    assert lengths[0]==lengths[1] and lengths[0] in (121,241)
    assert row["time"][0]==0 and row["time"][-1]==2400 and sorted(set(row["time"]))==row["time"]
    assert row["travel"]==row["cursor"][-2][0]-row["initial"][0]
    assert row["reverse"]==(row["onset"][0]>row["onset"][1])
    for i,only in enumerate(("only_a","only_b")):
        t=row["onset"][i]
        d=row["duration"][i]
        assert t in row["time"] and 210<d<1660 and (d-210)%6==0 and d%200
        assert row["due"][i]==(t+d if case in ("pair",only) else None)
    assert len({k for k,_ in row["applied"]})==len(row["applied"]) or any(i>=62 for _,i in row["applied"])
    assert all(math.isfinite(q) for point in row["cursor"] for q in point)


def emit():
    worlds={}
    tests={}
    measurements=[]
    grouped=defaultdict(list)
    examples=[]
    records=[]
    for f in sorted(report.DATA.glob("v2timed*/bell_exam.json")):
        root=f.parent.name
        cfg=read(root,"bell_exam")
        seed,arm=cfg["seed"],cfg["arm"]
        base=arm=="base"
        assert arm in ("charge","compensated","base","nominal")
        assert cfg["origin"]==21590021 and not (cfg["practice"] or cfg["updates"] or cfg["os_input"] or cfg["guard"] or cfg["usd"])
        parent=Path(cfg["checkpoint"]).parent
        verified=read(parent,"roundtrip" if base else arm)
        assert verified["sha256"]==cfg["sha256"] and verified["seed"]==seed
        info=dict(run=root,seed=seed,arm=arm,sha256=cfg["sha256"],device=cfg["device"])
        if not base:
            assert verified["added"]==200 and verified["fixed"]==88 and verified["state"]==26
            assert not any(verified["errors"]) and verified["fixture"]==read(parent,"original")
            assert verified["donor"]==read(Path(verified["timing"]).parent,"ready")["sha256"]
            bench=dict(**info,old=verified["fixture"]["correct"],parent=verified["source"],
                       state=sum(verified["dimensions"]["state"].values()),fitted=verified["added"])
            repeat=root+"again"
            if (report.DATA/repeat/"replay.json").exists():
                cut=read(root,"cut")
                turn=read(repeat,"replay")
                assert turn["ticks"]==10 and turn["n"]==32 and turn["bitwise"]
                assert turn["back"]==cut["sha256"] and turn["sha256"]==info["sha256"]
                assert turn["observations"]==cut["future"]
                bench.update(resumed=32,ticks=10,bitwise=True)
            records.append(bench)
        assert len(cfg["readings"])==(8 if base else 20)
        for item in cfg["readings"]:
            clock,case=item["clock"],item["case"]
            tables=read(root,clock+"_"+case)
            assert all(tables[k]==v for k,v in item.items())
            rows=tables["rows"]
            assert len(rows)==32 and set(r["i"] for r in rows)==set(range(32))
            key=(seed,arm,clock,case)
            assert key not in tests
            tests[key]=item
            assert worlds.setdefault(clock,item["proof"])==item["proof"]
            sample=None
            for row in rows:
                verify(row,case)
                result=grade(row)
                if not result["complete"] and sample is None:
                    sample=dict(**info,clock=clock,case=case,**{k:row[k] for k in
                         ("i","kind","onset","duration","due","proposed","rise","applied","reverse","faint")},
                         actual_ms=[(row["time"][t],k) for t,k in row["applied"]],
                         reached=result["hit"],safe=result["safe"])
            if sample:
                examples.append(sample)
            marks=summary(rows)
            assert marks==item["metrics"] and marks["reverse"]==16
            measurements.append(dict(**info,clock=clock,case=case,seconds=item["seconds"],
                                    proof=item["proof"],ticks=item["ticks"],**marks))
            grouped[seed,arm,case].extend(rows)
    aggregate=[]
    for (seed,arm,case),rows in grouped.items():
        assert len(rows)==128
        marks=summary(rows)
        matched=(seed,"base","pair")
        bench=dict(seed=seed,arm=arm,case=case,**marks)
        if matched in grouped:
            lit=summary(grouped[matched])
            count=marks["regular"]+marks["faint"]
            diff=100.*(marks["hit"]-lit["hit"])/count
            bench.update(difference=diff,motor=diff>=-3 and marks["hold"]<=1. and
                         marks["regular_hit"]>=.95*marks["regular"] and marks["faint_hit"]>=.85*marks["faint"] and
                         marks["quiet"]>=.99*marks["quiet_n"])
        parts=[q for q in measurements if (q["seed"],q["arm"],q["case"])==(seed,arm,case)]
        bench.update(timing_clocks=sum(x["timing_met"] for x in parts),seconds=sum(x["seconds"] for x in parts))
        if arm!="base" and case!="impostor":
            bench.update(count_met=marks["count"]>=.9*marks["n"],distance_met=marks["distance"]>=.9*marks["n"])
        aggregate.append(bench)
    if aggregate:
        report.output("bell_panels.csv",measurements)
        report.output("bell_results.csv",aggregate)
        report.output("bell_examples.csv",examples)
        report.output("bell_checks.csv",records)
        print(len(measurements),"rebuilt panels")


if __name__=="__main__":
    emit()
