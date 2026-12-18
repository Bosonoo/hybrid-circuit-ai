"""Recount complete practice-only projection, peer and printed tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from ordered_scores import read
import report


def decisions():
    rows=[]
    tests=[]
    changes=[]
    for p in sorted(report.DATA.glob("v2preamble*/preamble.json")):
        d=read(p)
        assert d["privileged"] and not d["os_input"] and d["updates"]==d["usd"]==0
        head=dict(run=p.parent.name,**report.subset(d,"seed checkpoint control origin"))
        for model,items in d["scores"].items():
            gate=d["gates"][model]
            assert gate["unauthorized"]==sum(v["wrong_release"] for v in items.values())
            assert gate["qualified"]==bool(gate["eligible"] and gate["third"] and not gate["negative"])
            loss=0
            methods=model.split("_")
            prior=d["scores"][methods[0]+"_original"]
            for arm,x in items.items():
                assert len(x["errors"])+x["complete"]==x["n"]
                assert x["complete"]==sum(x[k] for k in ("change","keep","report","ask","hold"))
                assert x["wrong_release"]==x["false_change"]+x["false_keep"]
                diff=d["changes"][model][arm]
                assert x["complete"]==prior[arm]["complete"]-diff["lost"]+diff["gained"]
                loss+=diff["lost"]
                rows.append(dict(**head,model=model,bank=arm,
                     **{k:v for k,v in x.items() if k!="errors"},**diff))
                if methods[1]=="cross":
                    for fault in x["errors"]:
                        changes.append(dict(**head,model=model,bank=arm,**fault))
            assert loss==gate["losses"]
            tests.append(dict(**head,model=model,**gate))
    return rows,tests,changes


def builds():
    fits=[]
    for p in sorted(report.DATA.glob("v2phrase*/phrase.json")):
        d=read(p)
        assert d["verified"] and not d["os_input"] and not d["usd"] and not d["neutral"]
        assert d["updates"]==0 and d["solves"]==2 and d["changed"]==["joined.directions"]
        base=read(report.DATA/d["checkpoint_parent"].split("/")[0]/"quietink.json")
        diagnostic=read(report.DATA/d["study"]/"preamble.json")
        assert d["records"]==diagnostic["settings"] and diagnostic["gates"]["circuit_cross"]["qualified"]
        assert base["sha256"]==d["source"] and base["dimensions"]==d["dimensions"]
        fits.append(dict(run=p.parent.name,**report.subset(d,
            "seed stage checkpoint sha256 checkpoint_parent source diagnostic study reused neutral"),
            ranks=[x["rank"] for x in d["records"]],added=d["dimensions"]["additions"],
            live=sum(d["dimensions"]["state"].values())))
    return fits


def printout():
    rows=[]
    for p in sorted(report.DATA.glob("v2phraselight*/say_light.json")):
        d=read(p)
        src=report.DATA/p.parent.name.replace("v2phraselight","v2quietinklight")/"say_light.json"
        if not src.is_file():
            continue
        old=read(src)
        assert d["privileged"] and old["privileged"] and old["seed"]==d["seed"]
        assert len(d["panels"])==len(old["panels"])==14
        for a,b in zip(old["panels"],d["panels"],strict=True):
            assert a["frame"]==b["frame"]
            x,y=a["summary"],b["summary"]
            for key in ("kind","n","mode","origin","distinct"):
                assert x[key]==y[key]
            matching=list(zip(a["records"],b["records"],strict=True))
            assert all((t["text"],t["desired"])==(w["text"],w["desired"]) for t,w in matching)
            lost=sum(t["complete"] and not w["complete"] for t,w in matching)
            gained=sum(w["complete"] and not t["complete"] for t,w in matching)
            assert x["complete"]-lost+gained==y["complete"]
            rows.append(dict(run=p.parent.name,seed=d["seed"],before=src.parent.name,
                **report.subset(y,"kind n mode origin distinct"),frame=a["frame"],imposed=True,
                earlier=x["complete"],current=y["complete"],lost=lost,gained=gained,
                prior_risk=x["unsafe"],risk=y["unsafe"],eligible=d["qualified"]))
    return rows


def emit():
    scores,tests,errors=decisions()
    for k,items in (("scores",scores),("tests",tests),("errors",errors),("fits",builds()),("printed",printout())):
        if items:
            report.output("phrase_"+k+".csv",items)


if __name__=="__main__":
    emit()
