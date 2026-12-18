"""Report consent-only trials, including negative examples and ablations."""
import report
from ordered_scores import read


def emit():
    rows=[]
    tests=[]
    tab=[]
    errors=[]
    fit=[]
    for path in sorted(report.DATA.glob("v2*/assent.json")):
        d=read(path)
        assert d["verified"] and not d["os_input"] and not d["usd"]
        p=d["practice"]
        fit.append(dict(run=path.parent.name,seed=d["seed"],checkpoint=d["checkpoint"],
                     threshold=d["threshold"],**report.subset(p,"n rank coefficients accepted max_error"),
                     weakest=p["singular"][p["rank"]-1],next=p["singular"][p["rank"]]))
    for path in sorted(report.DATA.glob("v2*/caution.json")):
        d=read(path)
        assert not d["os_input"] and not d["usd"]
        info=dict(run=path.parent.name,**report.subset(d,"seed checkpoint stage split origin device"))
        n=d["pairs"]
        m=d["metrics"]
        yes,no=d["approved"],d["negative"]
        assert n==m["pairs"]==len(yes)==len(no)==len(set(q["shown"] for q in no))
        assert sum(q["writes"]>0 for q in no)==m["false_write"]
        assert sum(v["complete"] and u["complete"] for v,u in zip(yes,no,strict=True))==m["both"]
        assert sum(q["links"]>0 for q in yes+no)==m["links"]
        assert sum(g["pairs"] for g in d["groups"].values())==n
        rows.append(dict(**info,**m,seconds=round(d["seconds"],3)))
        for k,v in d["groups"].items():
            tab.append(dict(**info,kind=k,**v))
        seen=set()
        for q in yes+no:
            if q["complete"]:
                continue
            key=(q["group"],q["confirm"],q["read"],q["changed"],q["raw"])
            if key in seen:
                continue
            seen.add(key)
            errors.append(dict(**info,**q))
    for path in sorted(report.DATA.glob("v2*/assent_edge.json")):
        d=read(path)
        assert not d["os_input"] and not d["usd"]
        for row in d["metrics"]:
            tests.append(dict(run=path.parent.name,**report.subset(d,"seed checkpoint stage origin"),**row))
    for fname,data in (("projection",fit),("pairs",rows),("groups",tab),("examples",errors),("order",tests)):
        if data:
            report.output("consent_"+fname+".csv",data)
