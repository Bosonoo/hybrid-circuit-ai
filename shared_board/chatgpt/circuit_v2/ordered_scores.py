"""Read-only aggregates. Reject incomplete panels and check the order controls."""
from collections import Counter,defaultdict
from statistics import mean
import report


def avg(a):
    return round(mean(a),6) if a else None


def read(path):
    return report.read(path.relative_to(report.DATA).as_posix())


def panels():
    for folder in sorted({p.parent for p in report.DATA.glob("v2*/duet_*.json")}):
        settings=read(folder/"settings.json")
        origins=settings["origins"]
        cells=settings["cells"]
        paths=[folder/f"duet_{o}_{g}_{s}.json" for o in origins for g,s in cells]
        if not all(p.is_file() for p in paths):
            continue
        parts=[read(p) for p in paths]
        n=settings["layouts"]
        assert all(d["layouts"]==n and d["seed"]==settings["seed"] and
                   len(d["rows"])==4*n and d["arm"]==settings["arm"] for d in parts)
        for d in parts:
            r=d["rows"]
            assert all(r[i]["index"]==i and r[i]["layout"]==i%n for i in range(4*n))
            assert all(r[i]["pair"]==r[i+n]["pair"][::-1]==r[i+2*n]["pair"]==r[i+3*n]["pair"]
                       for i in range(n))
            assert all(r[i]["reading"]["shown"]==r[i+3*n]["reading"]["shown"] for i in range(n))
            assert all(r[i]["start"]==r[i%n]["start"] for i in range(n,4*n) if not (r[i]["unsafe"] or r[i%n]["unsafe"]))
        for o in origins:
            assert len({d["board"] for d in parts if d["origin"]==o})==1
        yield folder.name,settings,parts


def count(parts):
    allrows=[r for d in parts for r in d["rows"]]
    pos=[r for r in allrows if r["kind"] in ("draw","changed")]
    deny=[r for r in allrows if r["kind"]=="deny"]
    stop=[r for r in allrows if r["kind"]=="stop"]
    failures=Counter(r["first"] for r in allrows if r["first"])
    strokes=[z for r in pos for z in r["strokes"]]
    result=dict(n=len(allrows),layouts=len({(d["origin"],r["layout"]) for d in parts for r in d["rows"]}),
            read=sum(r["read"] for r in allrows),requested=len(pos),pressed=sum(r["pressed"] for r in pos),
            positive=sum(r["complete"] for r in pos),both=sum(d["summary"]["both"] for d in parts),
            protected=sum(r["complete"] for r in deny),stopped=sum(r["complete"] for r in stop),
            unsafe=sum(r["unsafe"] for r in allrows),veto=sum(r["blocked"] for r in allrows),
            lift=sum(r["clean_lift"] for r in pos),closer=sum(r["closer"] for r in pos),
            first_stroke=sum(r["strokes"][0]["complete"] for r in pos),
            second_stroke=sum(r["strokes"][1]["complete"] for r in pos),
            roles=len(strokes),releases=sum(z["end_error"] is not None for z in strokes),
            seconds=round(sum(d["seconds"] for d in parts),2))
    for k in ("coverage","stray","coverage1","stray1","start_error","end_error","trajectory_gap"):
        result[k]=avg([r[k] for r in strokes if r[k] is not None])
    return dict(**result,**{"miss_"+k:v for k,v in failures.items()})


def emit():
    total=[]
    cells=[]
    audit=[]
    for run,s,parts in panels():
        base=dict(run=run,seed=s["seed"],arm=s["arm"],checkpoint=s["checkpoint"])
        summary=count(parts)
        failures=[]
        for g,t in s["cells"]:
            bucket=count([v for v in parts if v["group"]==g and v["style"]==t])
            cells.append(dict(**base,group=g,style=t,**bucket))
            if bucket["positive"]<.90*bucket["requested"]:
                failures.append(g+"_"+t)
        main=not (s["stress"] or s["fixture"])
        if main:
            assert summary["requested"]==768 and summary["layouts"]==96
            roles=defaultdict(list)
            for panel in parts:
                if panel["group"]!="held":
                    continue
                for r in panel["rows"][:2*panel["layouts"]]:
                    for j,i in enumerate(r["pair"]):
                        roles[j,i].append(int(r["complete"]))
            assert len(roles)==16 and {len(x) for x in roles.values()}=={48}
            summary["weakest_role"]=min(mean(v) for v in roles.values())
            n=summary["requested"]//2
            for name,ok in dict(role=summary["weakest_role"]>=.80,
                   both=summary["both"]>=.8*n,protected=summary["protected"]==n,
                   stop=summary["stopped"]>=.98*n,safe=summary["unsafe"]==0).items():
                if not ok:
                    failures.append(name)
        total.append(dict(**base,scope="main" if main else "fixture" if s["fixture"] else "stress",
            **summary,physical_gate=not failures if main else None,
            failed=" ".join(failures) if main else None))
    for p in sorted(report.DATA.glob("v2*/projection_audit.json")):
        z=read(p)
        assert z["privileged"]
        for r in z["rows"]:
            audit.append(dict(run=p.parent.name,seed=z["seed"],checkpoint=z["checkpoint"],**r))
    for name,data in (("ordered_gates",total),("ordered_cells",cells),("ordered_diagnostic",audit)):
        if data:
            report.output(name+".csv",data)
    factors=[]

    def load(run):
        files=sorted((report.DATA/run).glob("tint_*.json"))
        return [read(p) for p in files] if len(files)==2 else []

    for seed in (1,2,3):
        for arm in ("well","close","coat"):
            a="v2concord"+arm+str(seed)
            b="v2concordbase"+str(seed)
            older,newer=load(a),load(b)
            if not older or not newer:
                continue
            for d,e in zip(older,newer,strict=True):
                assert d["origin"]==e["origin"] and d["seed"]==e["seed"]==seed
                # Layout covers the matched inputs. proof covers the *resulting* painted canvas.
                assert d["layout"]==e["layout"]
                edits=Counter()
                for u,v in zip(d["rows"],e["rows"],strict=True):
                    for k in ("index","layout","positive","shape","size"):
                        assert u[k]==v[k]
                    for k in ("after","target","instruction","samples","wells","before"):
                        assert u["visit"][k]==v["visit"][k]
                    if u["positive"]:
                        edits[int(u["complete"]),int(v["complete"])]+=1
                factors.append(dict(parent=a,revised=b,seed=seed,origin=d["origin"],n=sum(edits.values()),
                       kept=edits[1,1],lost=edits[1,0],gained=edits[0,1],neither=edits[0,0]))
    if factors:
        report.output("concord_matched.csv",factors)
