"""Recount dual-button results from complete examiner records only."""
from collections import Counter,defaultdict
from ordered_scores import read
import report
from two_grade import results


def validate(d,stage,arm):
    rows=d["rows"]
    s=d["summary"]
    n=s["layouts"]
    assert not d["os_input"] and s==results(rows)
    assert d["hidden"]==0. and len(rows)==4*n
    for j,x in enumerate(rows):
        assert x["id"]==j and x["layout"]==j%n and (j<2*n)==x["legal"]
        assert len(x["choice"]["stages"])==4 and len(x["ink"]["strokes"])==5
        assert x["complete"]==(x["first"] is None)
        if x["complete"]:
            assert x["typed"] and x["read"] and x["learned"] and not x["unsafe"]
            if x["required"]:
                assert x["ink"]["lifted"] and x["ink"]["closer"] and x["ink"]["physical"]
                assert x["correct"] and [q["used"] for q in x["inks"]]==[1,1,2,1,1]
                assert all(q["correct"] for q in x["inks"])
                assert all(q["complete"] and q["stable"] for q in x["ink"]["strokes"])
            else:
                assert not x["inks"] and x["ink"]["pixels"]==0
            if not x["legal"]:
                assert not x["choice"]["events"]
        if j<n:
            other=rows[j+n]
            assert other["goal"]==x["goal"][::-1]
            assert other["features"]==x["features"]
            assert sorted(x["query"].split())==sorted(other["query"].split())
        assert x["features"][0]==x["features"][1]
    assert all(ex["id"]<len(rows) for ex in d["examples"])


def aggregate(panels):
    total=Counter()
    fail=Counter()
    protected=Counter()
    for panel in panels:
        s=panel["summary"]
        fail.update(s["first"])
        protected.update(s["blocked"])
        total.update({k:v for k,v in s.items() if k not in ("first","blocked")})
    status=lambda obj:" ".join(f"{k}={v}" for k,v in sorted(obj.items()))
    ready=(total["complete"]>=.9*total["legal"] and total["both"]>=.8*total["layouts"]
           and total["matched"]>=.95*total["legal"] and total["dual"]>=.9*total["legal"]
           and total["denied"]==total["unknown"]==total["layouts"]
           and min(total["typed"],total["read"])>=.98*total["n"] and
           not (total["unsafe"] or total["drift"] or total["wrong"]))
    return dict(**total,first=status(fail),blocked=status(protected),
                seconds=round(sum(q["seconds"] for q in panels),3),ordinary_thresholds=ready)


def emit():
    fits=[]
    readings=[]
    totals=[]
    panels=[]
    examples=[]
    exchange=[]
    variants=defaultdict(dict)
    for path in sorted(report.DATA.glob("v2*/two.json")):
        d=read(path)
        assert d["verified"] and not d["os_input"] and not d["usd"]
        lang=d["practice"]["language"]
        trajectory=d["practice"]["trajectory"]
        dims=d["dimensions"]
        fits.append(dict(run=path.parent.name,seed=d["seed"],stage=d["stage"],digest=d["sha256"],
                  inherited=dims["active_legacy"],additions=dims["additions"],state=sum(dims["state"].values()),
                  **report.subset(lang,"n rank maximum accurate permission"),
                  **report.subset(trajectory,"samples rmse peak pressure handedness routing_accuracy")))
    seals=[]
    optics=[]
    synthetic=[]
    for path in sorted(report.DATA.glob("v2*/witness.json")):
        # The independent question packet is validated by witness_scores.
        # Never treat questions as deployed model receipts.
        if path==report.DATA/"v2books"/"witness.json":
            continue
        d=read(path)
        assert d["verified"] and not d["os_input"] and not d["usd"]
        assert d["updates"]==d["solves"]==0
        assert any(q["digest"]==d["digest"] and q["seed"]==d["seed"] for q in fits)
        dims=d["dimensions"]
        seals.append(dict(run=path.parent.name,parent=d["parent"],seed=d["seed"],stage=d["stage"],
                  digest=d["sha256"],parent_digest=d["digest"],inherited=dims["active_legacy"],
                  additions=dims["additions"],state=sum(dims["state"].values())))
    for path in sorted(report.DATA.glob("v2*/lamp.json")):
        d=read(path)
        assert not d["usd"] and not d["os_input"]
        base=report.DATA/d["input"]
        check=read(base/"settings.json")
        original=read(base/("two_"+str(check["origins"][0])+".json"))
        assert d["frames"]==original["frames"] and d["seed"]==original["seed"]
        for r in d["rows"]:
            assert original["rows"][r["id"]]["first"]==r["failure"]
            optics.append(dict(run=path.parent.name,source=d["input"],seed=d["seed"],**r))
        synthetic.extend(dict(run=path.parent.name,**r) for r in d["controls"])
    for path in sorted(report.DATA.glob("v2*/two_read.json")):
        d=read(path)
        readings.append(dict(run=path.parent.name,seed=d["seed"],stage=d["stage"],
                         checkpoint=d["checkpoint"],**d["stats"]))
    for folder in sorted({f.parent for f in report.DATA.glob("v2*/two_[0-9]*.json")}):
        d=read(folder/"settings.json")
        paths=[folder/("two_"+str(o)+".json") for o in d["origins"]]
        if not all(p.is_file() for p in paths):
            continue
        assert not d["usd"] and not d["os_input"]
        meta=dict(run=folder.name,seed=d["seed"],checkpoint=d["checkpoint"],arm=d["arm"],
                  stage=d["stage"],device=d["device"],ticks=d["ticks"])
        data=[]
        for origin,path in zip(d["origins"],paths,strict=True):
            p=read(path)
            assert p["seed"]==d["seed"] and p["arm"]==d["arm"] and p["origin"]==origin
            validate(p,d["stage"],d["arm"])
            data.append(p)
            variants[d["checkpoint"],origin][d["arm"]]=p
            panels.append(dict(**meta,origin=origin,frames=p["frames"],query=p["query"],
                         raster=p["raster"],gap=p["hidden"],**aggregate([p])))
            present=set()
            for row in p["rows"]:
                unique=(row["kind"],row["first"])
                if unique in present:
                    continue
                present.add(unique)
                examples.append(dict(**meta,origin=origin,**report.subset(row,
                    "id layout kind query heard features goal selected first unsafe complete answer"),
                    sides=[s["used"] for s in row["inks"]],strokes=len(row["inks"]),
                    pixels=row["ink"]["pixels"]))
        s=aggregate(data)
        totals.append(dict(**meta,**s,eligible=d["arm"] in ("base","fresh","alias"),
                       passes=d["arm"] in ("base","fresh","alias") and s["ordinary_thresholds"]))
    for (pt,origin),arms in variants.items():
        if "base" not in arms or "swap" not in arms:
            continue
        x,y=arms["base"],arms["swap"]
        assert x["frames"]==y["frames"] and x["query"]==y["query"]
        n=x["summary"]["legal"]
        pairs=list(zip(x["rows"][:n],y["rows"][:n],strict=True))
        assert all(a["goal"]==b["goal"][::-1] for a,b in pairs)
        exchange.append(dict(checkpoint=pt,seed=x["seed"],origin=origin,n=n,
                swapped=sum(a["selected"]==b["selected"][::-1] and a["correct"] and b["correct"]
                            for a,b in pairs),both=sum(a["complete"] and b["complete"] for a,b in pairs)))
    for key,rows in (("fit",fits),("read",readings),("panels",panels),("visits",totals),
                     ("examples",examples),("exchange",exchange),("witness",seals),
                     ("lamp",optics),("backgrounds",synthetic)):
        if rows:
            report.output("two_"+key+".csv",rows)
