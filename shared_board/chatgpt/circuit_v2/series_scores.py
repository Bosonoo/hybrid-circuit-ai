"""Summarise fixed current and rendered order tests without reading weights."""
import report
from ordered_scores import read
from caution_test import score


def emit():
    panels=[]
    samples=[]
    comparisons=[]
    for p in sorted(report.DATA.glob("v2*/series_test.json")):
        d=read(p)
        assert d["os_input"] is False and not d["usd"]
        assert len(d["approved"])==len(d["negative"])==d["pairs"]
        assert score(d["approved"],d["negative"])==d["metrics"]
        descriptor=dict(run=p.parent.name,seed=d["seed"],checkpoint=d["checkpoint"],
                     split=d["split"],origin=d["origin"],device=d["device"],
                     seconds=round(d["seconds"],3),full=d["pairs"]==1024)
        for label,z in {"all":d["metrics"],**d["groups"]}.items():
            panels.append(dict(**descriptor,group=label,**z))
        observed=set()
        for a,b in zip(d["approved"],d["negative"],strict=True):
            assert a["group"]==b["group"]
            stamp=(a["group"],a["complete"],b["complete"],bool(b["writes"]))
            if stamp in observed:
                continue
            observed.add(stamp)
            samples.append(dict(**descriptor,group=b["group"],approved=a["shown"],other=b["shown"],
                         read_approved=a["heard"],read_other=b["heard"],approved_save=a["writes"],
                         other_save=b["writes"],other_activation=b["signal"],raw=a["raw"] or b["raw"],
                         both=a["complete"] and b["complete"]))
    for p in sorted(report.DATA.glob("v2*/series_probe.json")):
        d=read(p)
        assert d["os_input"] is False and not d["usd"]
        for record in d["panels"]:
            comparisons.append(dict(run=p.parent.name,seed=d["seed"],checkpoint=d["checkpoint"],
                              threshold=d["threshold"],**record))
    for name,rows in (("panels",panels),("pairs",samples),("controls",comparisons)):
        if rows:
            report.output("order_"+name+".csv",rows)
