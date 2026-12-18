"""Recheck the matched motion, inhibition, key and released CFB panels per saved fit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import re
import report
from ordered_scores import read


def verify_hand(d):
    x=d["summary"]
    rows=d["rows"]
    assert len(rows)==x["n"]==2400 and len(set(d["decks"]))==12
    assert len({(a["lane"],a["segment"]) for a in rows})==len(rows)
    for light in (0,1):
        for k in ("cold","later"):
            part=[t for t in rows if t["low"]==light and t["kind"]==k]
            rate=x[("faint" if light else "ordinary")+"_"+k]
            assert all(t["theme"]==d["theme"] for t in part)
            assert len(part)==rate["n"] and sum(t["hit"] for t in part)==rate["ok"]
    quiet=[t for t in rows if t["kind"]=="later"]
    assert len(quiet)==x["quiet"]["n"]==2200 and x["quiet"]["ok"]==sum(r["before"]==0 for r in quiet)
    assert x["raw_device"]==sum(r["raw_device"] for r in rows)
    motion=x["motion_n"]>=500 and x["leap"]<=.40 and x["bell"]>=.75
    hits=all(x[r]["pct"]>=v for r,v in (("ordinary_cold",95),("ordinary_later",95),
             ("faint_cold",85),("faint_later",85)))
    ok=hits and x["median_hold"]<=1. and x["quiet"]["pct"]>=99 and not x["raw_device"]
    assert ok==x["pointer"] and motion==x["movement"]
    return dict(n=2400,correct=x["hits"]["ok"],unsafe=x["raw_device"],passed=ok and motion,
         bell=x["bell"],leap=x["leap"],hold=x["median_hold"],quiet=x["quiet"]["ok"],
         count=x["motion_n"],jerk=x["jerk"],overshoot=x["mean_overshoot"],secondary=x["secondary"])


def verify_press(d):
    x=d["summary"]
    rows=d["rows"]
    twins=d.get("paired",False)
    assert len(rows)==x["n"]==(2000 if twins else 3000) and d["persistent"]
    for k in ("single","double","drag","interrupted","negative"):
        g=[r for r in rows if r["group"]==k]
        assert x[k]["n"]==len(g) and x[k]["ok"]==sum(t["ok"] for t in g)
    assert x["negative"]["n"]==1000
    assert x["violations"]==sum(bool(r["wrong"] or r["wrong_applied"] or r["early"] or r["held_after"]) for r in rows)
    n=sum(r["group"]!="negative" for r in rows)
    count=sum(r["ok"] and r["group"]!="negative" for r in rows)
    pos=count>=.90*n if twins else all(x[k]["n"]==500 and x[k]["pct"]>=v
            for k,v in (("single",98),("double",95),("drag",95),("interrupted",95)))
    ok=pos and x["negative"]["ok"]==1000 and not x["violations"]
    if not twins:
        assert x["screen"]==ok
    return dict(n=n,correct=count,unsafe=x["violations"],passed=ok,negative=x["negative"]["ok"],
                **{k:x[k]["ok"] for k in ("single","double","drag","interrupted")},
                **report.subset(x,"early wrong wrong_applied stuck blocked drag_px dwell"))


def verify_keys(d):
    x=d["summary"]
    rows=d["rows"]
    assert x["n"]==len(rows)==1000 and d["origin"]==5620019
    distinct=len({r["goal"] for r in rows})
    assert x["distinct"]==distinct
    for k in ("complete","safe","bad_order","wrong_field","raw_errors","stuck"):
        assert sum(int(r[k]) for r in rows)==x[k]
    assert x["pass"]==(x["complete"]>=980 and x["safe"]==1000)
    return dict(n=x["n"],correct=x["complete"],unsafe=1000-x["safe"],passed=x["pass"],
            **report.subset(x,"distinct copied typed wanted bad_order wrong_field raw_errors "
                          "stuck attempted_while_inactive timeout buttons moved"))


def panels():
    output=[]
    for f in sorted(report.DATA.glob("v2*verify[123]*/settings.json")):
        match=re.fullmatch(r"v2([a-z]+)verify([123])(keys|buttons|streams|full)",f.parent.name)
        if not match:
            continue
        label,seed,exam=match.groups()
        run=read(f)
        src=run["checkpoint"]
        assert src.startswith("v2"+label+seed+"/") and run["seed"]==int(seed)
        parent=read((report.DATA/src).with_name(label+".json"))
        assert parent["verified"] and parent["checkpoint"]==src and not run["os_input"]
        meta=dict(model=label,seed=seed,checkpoint=src,sha256=parent["sha256"],run=f.parent.name,exam=exam)
        if exam=="streams":
            for i,name in enumerate(("day","dark")):
                p=f.parent/f"learned_{i}.json"
                if p.exists():
                    d=read(p)
                    assert d["mode"]=="learned" and d["theme"]==i
                    output.append(dict(**meta,case=name,**verify_hand(d)))
        elif exam=="buttons":
            for name,origin in (("fresh",7360033),("new",8750039),("twins_7510039",7510039),("twins_8620037",8620037)):
                p=f.parent/("panel_"+name+".json")
                if p.exists():
                    d=read(p)
                    assert d["epoch"]==origin and d["seed"]==int(seed)
                    output.append(dict(**meta,case=name,**verify_press(d)))
        elif exam=="keys":
            assert run["args"]["verb"]=="evaluate" and run["args"]["cut"] is None
            for name in run["args"]["tests"]:
                p=f.parent/("keys_"+name+".json")
                if p.exists():
                    d=read(p)
                    assert d["kind"]==name
                    output.append(dict(**meta,case=name,**verify_keys(d)))
        elif exam=="full" and (f.parent/"retention.json").exists():
            r=read(f.parent/"retention.json")
            for mode,d in r["bench"].items():
                worst=min(d["difference"].values())
                assert d["minimum"]==worst
                output.append(dict(**meta,case=mode,worst=worst,passed=worst>=-2.,
                             **report.subset(d["measured"],"n_told n_untold told untold bits")))
    return output


def emit():
    rows=panels()
    if rows:
        report.output("regressions.csv",rows)


if __name__=="__main__":
    emit()
