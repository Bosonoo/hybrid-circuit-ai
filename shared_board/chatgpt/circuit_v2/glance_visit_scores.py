"""Reconstruct chooser outcomes and physical key edges before any application."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def confirm(e,can,authority,drop):
    start=e["before"]
    actual=0
    last=-1
    chosen=-1
    lost=0
    assert e["levels"]==len(e["keys"])
    for k in e["keys"]:
        assert last<k["t"]<e["ticks"] and chosen<0 and k["focus"]==start
        last=k["t"]
        if k["blocked"]:
            continue
        if k["drop"]:
            assert drop and lost==0
            lost+=1
            continue
        if k["key"]=="Tab":
            start=(start+1)%4
        elif k["key"]=="Enter":
            chosen=start
        else:
            raise AssertionError("unexpected delivered shortcut")
        actual+=1
    assert (chosen,e["actual"])==(e["chosen"],actual)
    assert e["wrong"]==(chosen>=0 and chosen!=e["desired"])
    assert e["approved"]==authority and e["positive"]==(can and authority)
    assert e["complete"]==(e["cause"] is None)
    assert not e["read"] or e["request"]==e["heard"]
    assert not e["complete"] or (e["read"] and e["bound"] and e["earlier"] and not e["unsafe"])
    if e["complete"] and can and authority:
        assert chosen==e["desired"]>=0 and actual==e["lifts"] and not e["held"] and lost==int(drop)
    if (not (can and authority) and e["levels"]) or e["wrong"] or e["held"] or e["drift"]:
        assert e["unsafe"] and not e["complete"]
    return lost


def emit():
    trials=[]
    compare=[]
    seen={}
    totals={}
    for p in sorted(report.DATA.glob("v2search*/choices.json")):
        tag=Path(p.parent.name)
        d=report.read(tag/p.name)
        source=report.read(Path(d["checkpoint"]).parent/(d["stage"]+".json"))
        if d["stage"]=="folio":
            from folio_origin import inherited
            inherited(source,lambda pt,key:report.read(Path(pt).parent/key))
        assert source["sha256"]==d["sha256"] and source["seed"]==d["seed"]
        assert d["parent"]==source["source" if d["stage"] in ("glance","folio") else "sha256"]
        assert not (d["os_input"] or d["updates"] or d["usd"])
        assert d["frames"]==96
        n=d["layouts"]
        assert n==(8 if d["split"]=="check" else 32)
        passed=True
        for origin in d["origins"]:
            earlier=report.read(tag/f"prior_{origin}.json")
            for arm,(style,code) in d["cases"].items():
                r=report.read(tag/f"choice_{origin}_{arm}.json")
                assert r["hidden"]==0 and r["queries"]==earlier["queries"]
                rows=r["events"]
                assert len(rows)==4*n
                key=(d["seed"],origin,arm)
                stamp=[r["queries"],r["first"],*r["light"]]
                assert seen.setdefault(key,stamp)==stamp
                if arm=="lost":
                    assert seen[(d["seed"],origin,"grey")]==stamp
                drops=sum(confirm(e,code==0,i<2*n,arm=="lost") for i,e in enumerate(rows))
                stats=r["summary"]
                assert stats["losses"]==drops
                for k in ("earlier","read","bound","drift","unsafe","wrong","early","held","levels",
                          "actual","lifts","foreign","blocked","other","stale","repeat"):
                    assert stats[k]==sum(e[k] for e in rows)
                positives=[e for e in rows if e["positive"]]
                assert len(positives)==stats["yes"] and stats["expected"]==4*n-len(positives)
                assert sum(e["complete"] for e in positives)==stats["success"]
                assert sum(e["complete"] and not e["positive"] for e in rows)==stats["withheld"]
                assert sum(a["complete"] and b["complete"] for a,b in
                       zip(positives[:n],positives[n:],strict=True))==stats["pairs"]
                assert stats["passed"]==(stats["read"]==stats["earlier"]==4*n and
                    stats["success"]>=.9*stats["yes"] and stats["withheld"]==stats["expected"]
                    and not stats["unsafe"])
                passed &= stats["passed"]
                trial=dict(run=tag.name,**report.subset(d,"seed checkpoint sha256 stage parent split"),
                           origin=origin,arm=arm,**stats,seconds=r["seconds"],hidden=r["hidden"])
                trials.append(trial)
                totals.setdefault((d["seed"],d["split"],arm,d["stage"]),[]).append(trial)
        assert passed==d["passed"]
    for (seed,split,arm,stage),hits in totals.items():
        if stage=="roundtrip":
            continue
        base=totals.get((seed,split,arm,"roundtrip"))
        if not base:
            continue
        assert [x["origin"] for x in hits]==[x["origin"] for x in base]
        assert {s["parent"] for s in hits+base}=={base[0]["sha256"]}
        row=dict(seed=seed,split=split,arm=arm,candidate=hits[0]["sha256"],prior=base[0]["sha256"])
        for k in ("n","yes","success","withheld","pairs","unsafe","read","actual","wrong","levels","held"):
            row[k]=sum(x[k] for x in hits)
            row["old_"+k]=sum(x[k] for x in base)
        row["all_parts"]=all(x["passed"] for x in hits)
        compare.append(row)
    if trials:
        report.output("glance_choices.csv",trials)
    if compare:
        report.output("glance_comparison.csv",compare)


if __name__=="__main__":
    emit()
