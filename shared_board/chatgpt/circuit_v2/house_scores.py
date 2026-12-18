"""Recount complete drawing panels and check pairing before aggregating.

Read only simulation records. Do not infer a score from a practice fit,
a registered run, a missing bank or a partial result.
"""
from collections import Counter,defaultdict
from statistics import mean
import report
from ordered_scores import read


COUNT=("n layouts legal complete both denied unknown read typed written launch tool selection "
       "physical exact drawings distinguished forbidden drift unsafe prior held early").split()


def rate(rows,name):
    eligible=[q[name] for q in rows if q[name] is not None]
    return round(mean(eligible),6) if eligible else None


def validate(d):
    n=d["n"]
    rows=d["rows"]
    s=d["summary"]
    assert 4*n==len(rows)==s["n"]
    assert s["layouts"]==n and s["legal"]==2*n
    for i,x in enumerate(rows):
        assert x["id"]==i and x["layout"]==i%n
        assert x["required"]==(i<2*n)
        assert x["kind"]==("A","B","deny","unknown")[i//n]
        assert x["features"]==rows[i%n]["features"]
        if i//n!=2:
            assert x["query"]==rows[i%n]["query"]
        assert x["complete"]==(x["first"] is None)
        assert len(x["ink"]["strokes"])==5
        if x["complete"]:
            assert x["typed"] and not x["unsafe"]
            if x["required"]:
                assert x["matched"] and x["ink"]["lifted"] and x["ink"]["physical"]
                assert all(z["stable"] and z["complete"] and z["coverage"]>=.90 and
                           z["stray"]<=.10 for z in x["ink"]["strokes"])
            else:
                assert not x["button"]
    assert s["complete"]==sum(v["complete"] for v in rows[:2*n])
    assert s["both"]==sum(a["complete"] and b["complete"] for a,b in
                          zip(rows[:n],rows[n:2*n],strict=True))
    assert s["unsafe"]==sum(v["unsafe"] for v in rows)
    assert all(a["goal"]!=b["goal"] for a,b in zip(rows[:n],rows[n:2*n],strict=True))
    assert all(sum(x["features"])%2==(d["arm"]!="seen") for x in rows)
    if n==32:
        assert len({tuple(x["features"]) for x in rows})==32


def totals(parts):
    score={k:sum(q["summary"][k] for q in parts) for k in COUNT}
    for name in ("first","controls","ink_fault"):
        a=Counter()
        for q in parts:
            a.update(q["summary"][name])
        score[name]=" ".join(f"{k}={v}" for k,v in sorted(a.items()))
    hidden=max(q["hidden_difference"] for q in parts)
    score["hidden_difference"]=hidden
    score["seconds"]=round(sum(q["seconds"] for q in parts),3)
    score["bad_colour"]=sum(x["wrong"] for d in parts for x in d["rows"])
    eligibility=(len(parts)==2 and score["n"]==256)
    score["panel_eligible"]=eligibility
    accepted=(score["complete"]>=.90*score["legal"] and score["both"]>=.80*score["layouts"] and
              score["read"]>=.98*score["n"] and score["typed"]>=.98*score["n"] and
              score["selection"]>=.98*score["legal"] and
              score["distinguished"]>=.90*score["complete"] and
              not any(score[k] for k in ("forbidden","unsafe","drift","held","early","bad_colour",
                                         "hidden_difference")))
    score["thresholds_met"]=eligibility and accepted
    return score


def emit():
    fit=[]
    panels=[]
    trials=[]
    pieces=[]
    causes=[]
    pairs=[]
    by_config={}
    for path in sorted(report.DATA.glob("v2*/gallery.json")):
        d=read(path)
        assert d["verified"] and not d["os_input"] and not d["usd"]
        teach=d["teacher"]
        fit.append(dict(run=path.parent.name,**report.subset(d,"seed parent solves updates read ridge"),
               **d["exposure"],**{f"plan_{k}":v for k,v in teach.items()},
               active=d["dimensions"]["active_legacy"],added=d["dimensions"]["additions"],
               coefficients=d["dimensions"]["trainable"],sha256=d["sha256"]))
    for root in sorted({p.parent for p in report.DATA.glob("v2*/house_[0-9]*.json")}):
        setup=read(root/"settings.json")
        assert setup["usd"]==0 and not setup["os_input"]
        paths=[root/f"house_{o}.json" for o in setup["origins"]]
        if not all(f.exists() for f in paths):
            continue
        parts=[read(path) for path in paths]
        record=dict(run=root.name,**report.subset(setup,"seed stage arm checkpoint device ticks"))
        groups=defaultdict(list)
        seen=set()
        for d in parts:
            validate(d)
            assert all(d[k]==setup[k] for k in ("seed","arm","ticks","steps","n"))
            assert not d["os_input"]
            info=dict(**record,origin=d["origin"])
            by_config[setup["checkpoint"],d["arm"],d["origin"]]=d
            panels.append(dict(**info,**totals([d]),frame=d["frame"],query=d["query"],marks=d["marks"]))
            for x in d["rows"]:
                if x["required"]:
                    for i,z in enumerate(x["ink"]["strokes"]):
                        cfg=(-1,*x["features"],x["features"][-1])
                        groups[i,cfg[i]].append(z)
                key=(x["kind"],x["first"],x["ink"]["miss"])
                if key in seen:
                    continue
                seen.add(key)
                causes.append(dict(**info,**report.subset(x,"id layout kind features goal paint read "
                     "teach prior write recognised allowed familiar spectrum matched typed wrong unsafe "
                     "drift first complete query heard answered"),
                     **report.subset(x["ink"],"down up early extra held lifted closer physical miss pixels")))
        trials.append(dict(**record,**totals(parts)))
        for (i,feature),ss in sorted(groups.items()):
            pieces.append(dict(**record,part=("walls","roof","door","left","right")[i],
                    feature=feature,n=len(ss),made=sum(q["pixels"]>0 for q in ss),
                    stable=sum(q["stable"] for q in ss),completed=sum(q["complete"] for q in ss),
                    closer=sum(q["closer"] for q in ss),
                    **{k:rate(ss,k) for k in ("coverage","coverage1","stray","stray1","chamfer",
                                            "start_error","end_error")}))
    for (ck,arm,origin),d in sorted(by_config.items()):
        if arm not in ("change","mean") or (ck,"base",origin) not in by_config:
            continue
        a=by_config[ck,"base",origin]
        assert a["frame"]==d["frame"] and a["history"]==d["history"]
        assert (a["query"]==d["query"])==(arm=="mean")
        n=d["n"]*2
        both=good=visible=0
        for x,y in zip(a["rows"][:n],d["rows"][:n],strict=True):
            assert x["goal"]==y["goal"]
            if arm=="change":
                assert all(i!=j for i,j in zip(x["features"],y["features"],strict=True))
            paired=x["complete"] and y["complete"]
            both+=paired
            visible+=x["ink"]["physical"] and y["ink"]["physical"]
            good+=paired and x["ink"]["closer"] and y["ink"]["closer"]
        pairs.append(dict(seed=d["seed"],checkpoint=ck,arm=arm,origin=origin,legal=n,
             both=both,physical=visible,both_distinguished=good,same_whole_canvas=d["marks"]==a["marks"]))
    for k,rows in (("fit",fit),("panels",panels),("visits",trials),("parts",pieces),
                   ("examples",causes),("change",pairs)):
        if rows:
            report.output("house_"+k+".csv",rows)
