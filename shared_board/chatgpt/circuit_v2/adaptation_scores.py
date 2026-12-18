"""The motion age and sheet optical interventions, separate from visit scores."""
from ordered_scores import read
import report


def emit():
    timing=[]
    sheets=[]
    controls=[]
    trained=[]
    for tag in ("late_light","temporal"):
        for p in sorted(report.DATA.glob("v2*/"+tag+".json")):
            q=read(p)
            assert not q["os_input"] and q["usd"]==0
            fit=tag=="temporal"
            if fit:
                assert q["verified"]
                if q["solves"]:
                    original=read(p.with_name("practice.json"))
                    assert q["practice"]==original["measure"]
            trial=q["test"] if fit else q
            for arm,values in trial["summary"].items():
                timing.append(dict(run=p.parent.name,condition=arm,
                     **report.subset(q,"seed checkpoint transfer solves gain"),origin=trial["origin"],
                     **values))
    for p in sorted(report.DATA.glob("v2*/sheet_audit.json")):
        q=read(p)
        assert q["privileged"] and not q["os_input"]
        meta=dict(run=p.parent.name,**report.subset(q,"seed checkpoint input"))
        for z in q["paths"]:
            for arm in ("actual","seen","no_ink","no_cursor","receipt","median"):
                sheets.append(dict(**meta,arm=arm,**report.subset(z,"origin index ticks pixels colour gap "
                       "deviation error miss stable"),**z[arm]))
        controls.extend(dict(**meta,**z) for z in q["controls"])
    for p in sorted(report.DATA.glob("v2*/ground.json")):
        q=read(p)
        assert q["verified"] and not q["os_input"] and q["usd"]==0
        a=q["practice"]
        trained.append(dict(run=p.parent.name,**report.subset(q,"seed checkpoint stage origin parent "
                       "solves transfer sha256"),**report.subset(a,"scale unnormalised pages change"),
                       added=q["dimensions"]["additions"],
                       **{k+"_"+f:v for k in ("before","after") for f,v in a.get(k,{}).items()}))
    for name,rows in (("age_episodes",timing),("sheet_response",sheets),
                     ("sheet_controls",controls),("sheet_training",trained)):
        if rows:
            report.output(name+".csv",rows)
