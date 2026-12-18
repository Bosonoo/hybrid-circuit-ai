"""Results from fitted contacts. Never equate a response class with an action."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from ordered_scores import read
import report


def emit():
    fits=[]
    comparisons=[]
    failures=[]
    controls={}
    decks={}
    digests={}
    for path in sorted(report.DATA.glob("v2*/say_fit.json")):
        d=read(path)
        assert d["privileged"] and not d["os_input"] and not d["usd"]
        assert [r["step"] for r in d["updates"]]==list(range(d["start"]+1,d["until"]+1))
        seed=d["seed"]
        assert decks.setdefault(seed,(d["plan"],d["cases"]))==(d["plan"],d["cases"])
        if d["compare"]:
            assert d["delta"]==0.
        fits.append(dict(run=path.parent.name,
            **report.subset(d,"seed method units parameters start until compare delta seconds plan"),
            digest=d["checkpoints"][-1]["sha256"],loss=d["updates"][-1]["loss"]))
        for method,scores in d.get("scores",{}).items():
            if method!=d["method"]:
                if (seed,method) in controls:
                    assert controls[seed,method]==scores
                    continue
                controls[seed,method]=scores
            for split,values in scores.items():
                data={k:v for k,v in values.items() if k!="errors"}
                meta=dict(run=path.parent.name,seed=seed,method=method,split=split)
                assert data["complete"]+len(values["errors"])==data["n"]
                assert data["wrong_release"]==data["false_change"]+data["false_keep"]
                assert data["complete"]==sum(data[q] for q in ("ask","change","keep","report","hold"))
                assert digests.setdefault(split,d["cases"][split])==d["cases"][split]
                comparisons.append(dict(**meta,**data,passes_all=d["passes"][method]))
                samples=set()
                for entry in values["errors"]:
                    key=entry["expected"],entry["heard"]
                    if key not in samples:
                        failures.append(dict(**meta,**entry))
                        samples.add(key)
    gaps=[]
    detail=[]
    for path in sorted(report.DATA.glob("v2*/say_gaps.json")):
        d=read(path)
        assert d["privileged"] and not d["os_input"] and not d["usd"]
        for row in d["eligible"]:
            gaps.append(dict(run=path.parent.name,**row))
        detail.extend(dict(run=path.parent.name,**row) for row in d["failed"])
    seals=[]
    combined=[]
    warnings=[]
    optical=[]
    for path in sorted(report.DATA.glob("v2*/order_support.json")):
        d=read(path)
        assert d["privileged"] and d["verified"] and not d["os_input"] and d["usd"]==0
        contact=next(x for x in fits if x["digest"]==d["contact"])
        control=next(x for x in fits if x["digest"]==d["control"])
        assert contact["plan"]==control["plan"] and contact["method"]=="circuit" and control["method"]=="gru"
        assert contact["seed"]==control["seed"]==d["seed"]
        seals.append(dict(run=path.parent.name,**report.subset(d,"seed parent digest circuit contact compared control sha256 ranks"),
                coefficients=d["dimensions"]["additions"],live=sum(d["dimensions"]["state"].values())))
        for method,scores in d["scores"].items():
            for split,z in scores.items():
                old=d["scores"][method.replace("_order","")][split]
                meta=dict(run=path.parent.name,seed=d["seed"],method=method,split=split)
                assert z["release"]<=old["release"]
                assert z["n"]==len(z["errors"])+z["complete"]
                assert z["wrong_release"]==z["false_change"]+z["false_keep"]
                combined.append(dict(**meta,**{k:v for k,v in z.items() if k!="errors"},
                                     pass_directions=d["passes"][method]))
                if method.endswith("_order"):
                    warnings.extend(dict(**meta,**x) for x in z["errors"])
    for path in sorted(report.DATA.glob("v2*/say_light.json")):
        d=read(path)
        assert d["privileged"] and not d["os_input"] and not d["usd"]
        for test in d["panels"]:
            z=test["summary"]
            assert z["n"]==len(test["records"])
            assert all(sum(x[k] for x in test["records"])==z[k] for k in
                       ("complete","unsafe","physical","changed","read","fired","motion"))
            miss=[x["text"] for x in test["records"] if not x["complete"]]
            optical.append(dict(run=path.parent.name,seed=d["seed"],stage=d["stage"],
                         imposed=True,frame=test["frame"],**z,first=miss[0] if miss else ""))
    motor=[]
    for path in sorted(report.DATA.glob("v2*/mature.json")):
        d=read(path)
        assert d["verified"] and not d["usd"] and not d["os_input"] and d["neutral"]==0.
        assert all(v["approved"] for v in d["review"])==d["optics"]
        meta=report.subset(d,"seed stage checkpoint_parent source hand hand_digest sha256 optics")
        motor.append(dict(run=path.parent.name,**meta,inherited=d["dimensions"]["active_legacy"],
                        additions=d["dimensions"]["additions"],live=sum(d["dimensions"]["state"].values())))
    for stem,z in (("order",combined),("order_fits",seals),("order_errors",warnings),
                   ("light",optical),("joint",motor),("fits",fits),("direct",comparisons),("examples",failures),
                   ("positive_support",gaps),("negative_support",detail)):
        if z:
            report.output("say_"+stem+".csv",z)


if __name__=="__main__":
    emit()
