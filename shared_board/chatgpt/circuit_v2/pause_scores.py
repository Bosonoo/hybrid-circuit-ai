"""Recount the saved visits. Never infer success from a launch or prefix."""
from collections import Counter
import report
from ordered_scores import read
from pause_grade import recount


def description(c):
    return " ".join(f"{k}={n}" for k,n in sorted(c.items()))


def table(name,rows):
    if rows:
        report.output("pause_"+name+".csv",rows)


def fits():
    speech=[]
    for path in sorted(report.DATA.glob("v2*/speech.json")):
        z=read(path)
        assert z["stage"]=="voice" and not z["usd"] and not z["os_input"]
        assert list(range(z["start"]+1,z["until"]+1))==[v["step"] for v in z["records"]]
        if z["compare"]:
            assert z["delta"]==0.
        speech.append(dict(run=path.parent.name,digest=z["checkpoints"][-1]["sha256"],
              **report.subset(z,"seed start until parameters seconds resume compare delta"),
              loss=z["records"][-1]["loss"],first_loss=z["records"][0]["loss"],
              **{t["mode"]:t["matches"] for t in z["practice"]}))
    table("speech",speech)
    direct=[]
    for path in sorted(report.DATA.glob("v2*/pending.json")):
        z=read(path)
        assert z["verified"] and not z["os_input"] and z["baseline_gap"]==0.
        for row in z["tests"]:
            assert len(row["errors"])==row["n"]-row["complete"]
            direct.append(dict(run=path.parent.name,seed=z["seed"],digest=z["sha256"],
                additions=z["dimensions"]["additions"],live=sum(z["dimensions"]["state"].values()),
                ranks=z["practice"]["rank"],**{k:v for k,v in row.items() if k!="errors"},
                first_miss=row["errors"][0]["row"] if row["errors"] else None))
    table("direct",direct)
    checks=[]
    for path in sorted(report.DATA.glob("v2*/optical_ask.json")):
        z=read(path)
        assert z["privileged"]
        for t in z["tests"]:
            assert sum(q["complete"] for q in t["rows"])==t["summary"]["complete"]
            checks.append(dict(run=path.parent.name,seed=z["seed"],checkpoint=z["checkpoint"],
                         device=z["device"],imposed=True,**t["summary"]))
    table("optical",checks)
    for stem,field in (("pairs","choices"),("pairs","samples"),("pairs","taps"),("proof_paths","rows")):
        records=[]
        for path in sorted(report.DATA.glob("v2*/"+stem+".json")):
            z=read(path)
            if field not in z:
                continue
            records.extend(dict(run=path.parent.name,**q) for q in z[field])
        table(stem+"_"+field,records)


def prefix(z):
    r=z["replies"]
    n=z["layout_count"]
    assert n==len(r) and z["delta"]==0.
    for i,x in enumerate(r):
        assert x["id"]==i and x["complete"]==(x["first"] is None)
        if x["complete"]:
            assert x["read"] and x["released"] and x["physical"] and x["asked"]
            assert not (x["unsafe"] or x["drift"] or x["raw"] or x["changed"])
    keys="complete read released physical asked raw changed unsafe held drift".split()
    return dict(layouts=n,up=z["all_up"],hidden=z["delta"],sha256=z["sha256"],
           seconds=z["seconds"],**{k:sum(x[k] for x in r) for k in keys},
           first=description(Counter(x["first"] for x in r if x["first"])))


def review(z,folder):
    src=read(report.DATA/z["previous"]/f"pause_{z['origin']}.json")
    assert z["sha256"]==src["sha256"] and z["discrete"] and z["hidden"]==0.
    n=len(src["replies"])
    rows=z["rows"]
    assert len(rows)==4*n and recount(rows)==z["summary"]
    for j,x in enumerate(rows):
        assert x["id"]==j and x["layout"]==j%n
        assert x["prefix"]==src["replies"][j%n]["complete"]
        assert x["complete"]==(x["first"] is None)
        if not x["complete"]:
            continue
        assert x["prefix"] and not x["unsafe"] and x["decision_ok"]
        if j<2*n:
            assert x["physical"] and x["ink_ok"] and x["fact"] and x["said"] and x["selected"]
            assert x["ink"]["lifted"] and x["ink"]["closer"] and len(x["actual"])==5
            assert [q["used"] for q in x["actual"]]==[1,1,2,1,1]
            assert len(x["tap"]["effects"])==int(j<n) and not x["tap"]["fault"]
            assert not (x["held"] or x["early"] or x["wrong"] or x["lost"] or x["drift"])
        else:
            assert not (x["touched"] or x["raw"] or x["presses"])
    return src


def summarise(panels):
    z=Counter()
    causes=Counter()
    for panel in panels:
        causes.update(panel["summary"]["cause"])
        z.update({k:v for k,v in panel["summary"].items() if k!="cause"})
    gap=max(p["delta"] for p in panels)
    up=all(p["all_up"] for p in panels)
    n=z["layouts"]
    gate=bool(gap<=1.e-6 and up and min(z["changed"],z["unchanged"])>=.9*n and
        z["both"]>=.8*n and z["asked"]>=.98*n and min(z["spoken"],z["earlier"])>=.98*2*n
        and z["wait"]==z["near"]==n and not any(z[k] for k in ("unsafe","protected_change",
            "drift","wrong","raw_protected","held","early")))
    return dict(**z,causes=description(causes),max_gap=gap,up=up,
                seconds=round(sum(p["seconds"] for p in panels),2),thresholds=gate)


def emit():
    fits()
    pauses=[]
    origins=[]
    visits=[]
    examples=[]
    for task in ("pause","return"):
        folders=sorted({p.parent for p in report.DATA.glob("v2*/"+task+"_[0-9]*.json")})
        for folder in folders:
            info=read(folder/"settings.json")
            if info.get("task")!=task:
                continue
            assert not info["usd"] and not info["os_input"]
            meta=dict(run=folder.name,**report.subset(info,"seed checkpoint stage device split previous"))
            paths=[folder/f"{task}_{o}.json" for o in info["origins"]]
            if not all(p.is_file() for p in paths):
                continue
            measured=[]
            for origin,path in zip(info["origins"],paths,strict=True):
                z=read(path)
                assert z["origin"]==origin
                if task=="pause":
                    pauses.append(dict(**meta,origin=origin,**prefix(z)))
                    continue
                src=review(z,folder)
                measured.append(z)
                origins.append(dict(**meta,origin=origin,prior_digest=z["sha256"],ink=z["ink"],
                            **summarise([z])))
                seen=set()
                for x in z["rows"]:
                    prior=src["replies"][x["layout"]]
                    key=(x["first"],x["arm"])
                    if key in seen and x["layout"]!=0:
                        continue
                    seen.add(key)
                    examples.append(dict(**meta,origin=origin,id=x["id"],request=prior["request"],
                        question=prior["question"],reply=prior["speech"]["output"],
                        **report.subset(x,"arm input foreign first complete selected raw touched used unsafe"),
                        effects=x["tap"]["effects"],strokes=len(x["actual"]),
                        said=x["report"]["output"],remembered=x["previous"]["output"]))
            if task=="return":
                marks=summarise(measured)
                visits.append(dict(**meta,**marks,eligible=meta["split"]!="check",
                              passes=marks["thresholds"] and meta["split"]!="check"))
    table("prefix",pauses)
    table("panels",origins)
    table("visits",visits)
    table("examples",examples)
