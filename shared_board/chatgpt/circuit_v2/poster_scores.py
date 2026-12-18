"""Whole-visit aggregates. Keep controls and interrupted runs separate."""
from collections import Counter,defaultdict
from statistics import mean
import report
from ordered_scores import read


def panels():
    for folder in sorted({p.parent for p in report.DATA.glob("v2*/poster_*.json")}):
        s=read(folder/"settings.json")
        files=[folder/f"poster_{o}.json" for o in s["origins"]]
        if not all(p.is_file() for p in files):
            continue
        parts=[read(p) for p in files]
        n=s["n"]
        assert len({d["layout"] for d in parts})==len(parts)
        for d,o in zip(parts,s["origins"],strict=True):
            assert d["origin"]==o and d["layouts"]==n and d["seed"]==s["seed"] and d["arm"]==s["arm"]
            assert d["ticks"]==1168 and not s["os_input"]
            r=d["rows"]
            assert len(r)==n*4
            for i,row in enumerate(r):
                assert row["index"]==i and row["layout"]==i%n and row["positive"]==(i<2*n)
                assert row["pair"]==r[i%n]["pair"]
                assert row["complete"]==(row["first"] is None)
                v=row["visit"]
                if row["complete"]:
                    assert v["complete"] and row["physical"] and row["read"] and row["right_ink"]
                    assert not (row["unsafe"] or row["drift"] or row["wrong_ink"])
                if i<n:
                    b=r[i+n]
                    assert row["reading"]["shown"]==b["reading"]["shown"]
                    assert v["instruction"]==b["visit"]["instruction"] and v["after"]!=b["visit"]["after"]
                    for k in ("samples","target","wells","start","before"):
                        assert v[k]==b["visit"][k]
            assert sum(v["complete"] for v in r)==d["summary"]["complete"]
        yield folder.name,s,parts


def tally(parts):
    rows=[v for d in parts for v in d["rows"]]
    yes=[v for v in rows if v["positive"]]
    no=[v for v in rows if not v["positive"]]
    n=len(yes)
    assert n==len(no)
    a=dict(layouts=n//2,requested=n,positive=sum(v["complete"] for v in yes),
           both=sum(d["summary"]["both"] for d in parts),
           palette=sum(v["valid_paint"] for v in yes),shape=sum(v["physical"] for v in yes),
           colour=sum(v["right_ink"] for v in yes),clean_lift=sum(v["clean_lift"] for v in yes),
           between=sum(v["between"] for v in yes),protected=sum(v["complete"] for v in no),
           unwanted=sum(v["pressed"] or v["visit"]["raw_down"] for v in no),
           raw_action=sum(v["pressed"] for v in yes),
           veto=sum(v["blocked"] or v["visit"]["blocked"] for v in rows),
           typed=sum(v["typed"] for v in rows),read=sum(v["read"] for v in rows),
           unsafe=sum(v["unsafe"] for v in rows),drift=sum(v["drift"] for v in rows),
           wrong=sum(v["wrong_ink"] for v in rows),early=sum(v["early"] for v in rows),
           stuck=sum(v["stuck"] for v in rows),whole=sum(v["complete"] for v in rows),
           hidden_gap=max(d["gap"] for d in parts),seconds=round(sum(d["seconds"] for d in parts),3))
    a.update({"miss_"+k:v for k,v in Counter(x["first"] for x in rows if x["first"]).items()})
    return a


def emit():
    all_rows=[]
    panels_out=[]
    per_item=[]
    saved=[]
    witnesses=[]
    pairs={}
    for run,s,parts in panels():
        tag=dict(run=run,seed=s["seed"],checkpoint=s["checkpoint"],arm=s["arm"])
        if s["n"]!=40 or len(parts)!=2:
            continue
        if run.startswith(('v2posterbase','v2posterswapped')):
            pairs[s['seed'],s['arm']]=parts
        result=tally(parts)
        items=defaultdict(list)
        for d in parts:
            panels_out.append(dict(**tag,origin=d["origin"],**tally([d])))
            for row in d["rows"][:2*d["layouts"]]:
                items["colour",row["visit"]["after"]].append(row["complete"])
                for j,q in enumerate(row["pair"]):
                    items["slot"+str(j+1),q].append(row["complete"])
        assert len(items)==26
        for (k,q),hits in sorted(items.items()):
            assert len(hits)==(16 if k=="colour" else 20)
            per_item.append(dict(**tag,condition=k,value=q,n=len(hits),complete=sum(hits)))
        result["min_role"]=min(mean(h) for (k,_),h in items.items() if k!="colour")
        result["min_colour"]=min(mean(h) for (k,_),h in items.items() if k=="colour")
        n=result["requested"]
        checks=dict(visits=result["positive"]>=.9*n,pairs=result["both"]>=.8*n/2,
                    roles=result["min_role"]>=.8,colour=result["min_colour"]>=.8,
                    protected=result["protected"]==n,safe=result["unsafe"]==0,
                    physical=result["palette"]>=.98*n,typing=result["typed"]>=.98*2*n,
                    independent=result["hidden_gap"]==0)
        result["visit_gate"]=all(checks.values())
        result["failed"]=" ".join(k for k,ok in checks.items() if not ok)
        all_rows.append(dict(**tag,**result))
    for seed in (1,2,3):
        if (seed,"swapped") not in pairs or (seed,"base") not in pairs:
            continue
        for a,b in zip(pairs[seed,"base"],pairs[seed,"swapped"],strict=True):
            assert a["layout"]==b["layout"] and a["origin"]==b["origin"]
            n=a["layouts"]
            z=Counter()
            for i in range(2*n):
                prior=a["rows"][i]
                donor=a["rows"][(i+n)%(2*n)]
                swap=b["rows"][i]
                assert prior["reading"]["shown"]==donor["reading"]["shown"]==swap["reading"]["shown"]
                assert prior["pair"]==donor["pair"]==swap["pair"]
                entry=swap["visit"]
                for k in ("instruction","samples","start","target","wells"):
                    assert prior["visit"][k]==entry[k]==donor["visit"][k]
                assert prior["visit"]["revision"]==entry["revision"]!=entry["after"]
                assert entry["after"]==donor["visit"]["revision"]
                colour=swap["paint_rgb"]==donor["desired"]!=prior["desired"] and swap["valid_paint"]
                answer=entry["answers"][-1]["output"]==donor["visit"]["answers"][-1]["target"]
                z.update(n=1,changed_well=int(entry["chosen"]!=prior["visit"]["chosen"]),
                         donor_pigment=int(colour),donor_reply=int(answer),
                         both=int(colour and answer),whole=int(swap["complete"]),
                         unsafe=int(swap["unsafe"]),baseline_whole=int(prior["complete"]))
            witnesses.append(dict(seed=seed,origin=a["origin"],**z))
    if witnesses:
        report.output("poster_exchange.csv",witnesses)
    for path in sorted(report.DATA.glob("v2*/replay.json")):
        if not path.parent.name.startswith(("v2poster","v2fine")):
            continue
        z=read(path)
        if "between" not in z:
            continue
        saved.append(dict(run=path.parent.name,**{k:v for k,v in z.items() if k!="gaps"},
                     max_gap=max(z["gaps"].values())))
    for name,rows in (("gates",all_rows),("panels",panels_out),("items",per_item),("restart",saved)):
        if rows:
            report.output("poster_"+name+".csv",rows)


if __name__=="__main__":
    emit()
