"""Recount the discrete key practice, whole answers and inter-key stalls."""
import collections
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import folio_origin
import report


def practice(points):
    assert len(points)==17 and points[0]["ok"]
    scores=[]
    for i,row in enumerate(points):
        assert 0<=row["shift"]<=row["total"] and 0<=row["key"]<=row["total"]
        assert row["ok"]==(not row["broken"] and row["total"]<=points[0]["total"])
        if row["ok"]:
            scores.append((row["shift"],row["weak"],row["key"],i))
    return min(scores)[-1] if points[0]["shift"] else 0


def gaps(view):
    all_gaps=[]
    fields=[r for g in view["turns"] for r in g]
    for r in fields:
        events=r["events"]
        pairs=list(zip(events,events[1:]))
        assert all(y[0]>x[0] for x,y in pairs)
        all_gaps.extend((y[0]-x[0],x[1],y[1]) for x,y in pairs)
    long=[(x,y) for gap,x,y in all_gaps if gap>6]
    top=collections.Counter(long).most_common(1)
    return dict(gaps=len(all_gaps),long_gaps=len(long),longest=max((i for i,_,_ in all_gaps),default=0),
                common=top[0][0] if top else None,occurrences=top[0][1] if top else 0,
                ack_errors=sum(not r["generated"] for g in view["turns"][:2] for r in g))


def audit(by):
    from penpal_scores import transfer
    def read(pt,key):
        return report.read(Path(pt).parent/key)
    snapshots=[]
    columns=[]
    for method in ("caser","greet"):
        for path in sorted(report.DATA.glob(f"v2{method}[123]/{method}.json")):
            record=report.read(path.relative_to(report.DATA))
            assert record["stage"]=="rehearse_"+method
            base=folio_origin.lesson(record,read)
            folio_origin.restored(folio_origin.calibrated(base,read),read)
            history=read(record["checkpoint"],"fixture.json")
            assert len(history)==12
            assert record["lost"]==sum(x["loss"] for x in history)
            assert record["legacy"]==sum(x["said"]==x["wanted"] for x in history)
            title=dict(method=method,seed=record["seed"],sha256=record["sha256"],run=path.parent.name)
            snapshots.append(dict(**title,**report.subset(record,"source case baseline paired selected "
                             "observations legacy lost seconds total_seconds"),**record["check"]))
            if method=="greet":
                continue
            result=read(record["checkpoint"],"sweep.json")
            assert [x["column"] for x in result]==list(range(1,65))
            assert [x["fraction"] for x in result]==record["fractions"]
            for profile in result:
                x=profile["sweep"]
                j=profile["fraction"]
                assert j==practice(x) and x[j]["broken"]==0
                row=dict(**title,column=profile["column"],fraction=j/16)
                for k,n in (("early",0),("final",j),("full",16)):
                    row.update({k+"_"+name:v for name,v in x[n].items()})
                columns.append(row)
    if columns:
        report.output("caser_columns.csv",columns)
    if snapshots:
        report.output("caser_fit.csv",snapshots)
    all_rows=[]
    compared=[]
    linked={}
    for (seed,method,mode),saved in sorted(by.items()):
        if method not in ("relink","case","caser","salute","greet"):
            continue
        raw=report.read(Path(saved["run"])/(mode+".json"))
        test=transfer(raw)
        data=dict(**report.subset(saved,"run seed method sha256 scene mode visits printed generated final "
                   "passed unsafe stuck continued safe"),**gaps(raw))
        for k,v in test.items():
            assert data.setdefault(k,v)==v
        data["agreement"]=data["same"]==720
        all_rows.append(data)
        linked[seed,method,mode]=data
    if all_rows:
        report.output("physical_letters.csv",all_rows)
    # Paired tests must have the same hidden lessons, visual hashes and display condition.
    for stage,baseline in (("caser","relink"),("greet","salute"),("greet","caser")):
        for seed in (1,2,3):
            for mode in ("clean","late_wrong","foreign"):
                a=linked.get((seed,stage,mode))
                b=linked.get((seed,baseline,mode))
                if not a or not b:
                    continue
                assert a["scene"]==b["scene"]
                s=next(k for k in snapshots if k["sha256"]==a["sha256"])
                want=s["baseline" if baseline=="relink" else "paired" if baseline=="caser" else "source"]
                assert b["sha256"]==want
                clean=a["safe"] and not a["unsafe"] and not a["stuck"] and s["legacy"]==12 and not s["lost"]
                compared.append(dict(seed=seed,stage=stage,baseline=baseline,mode=mode,scene=a["scene"],
                              old=b["visits"],new=a["visits"],before_stuck=b["stuck"],after_stuck=a["stuck"],
                              before_ack=b["ack_errors"],after_ack=a["ack_errors"],
                              before_long=b["long_gaps"],after_long=a["long_gaps"],agreement=a["agreement"],
                              primary=clean and a["agreement"] and a["generated"]>=b["generated"]-.02*720,
                              secondary=clean and a["same"]>=.99*720 and a["generated"]>=b["generated"]-.02*720,
                              visits=a["passed"],final=a["final"],safe=clean))
    if compared:
        report.output("caser_comparisons.csv",compared)
