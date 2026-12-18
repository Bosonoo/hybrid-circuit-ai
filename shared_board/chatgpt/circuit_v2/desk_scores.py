"""Summarise actual simulator visits without generating or rerunning trials."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def panels():
    for folder in sorted({p.parent for p in report.DATA.glob("v2*/desk_[0-9]*.json")}):
        if folder.name=="v2deskcheck1":  # truncated before the first pair, see ledger
            continue
        s=read(folder/"settings.json")
        paths=[folder/f"desk_{o}.json" for o in s["origins"]]
        if not all(f.is_file() for f in paths):
            continue
        docs=[read(p) for p in paths]
        n=s["n"]
        assert len({d["proof"] for d in docs})==len(docs)
        for d,origin in zip(docs,s["origins"],strict=True):
            rows=d["rows"]
            assert d["seed"]==s["seed"] and d["arm"]==s["arm"]
            assert d["layouts"]==n and len(rows)==4*n and d["origin"]==origin
            assert not d["os_input"] and d["steps"]==640
            assert d["summary"]["complete"]==sum(v["complete"] for v in rows)
            for i,r in enumerate(rows):
                assert r["index"]==i and r["layout"]==i%n and r["pair"]==rows[i%n]["pair"]
                assert r["positive"]==(i<2*n) and r["complete"]==(r["first"] is None)
                if i<n:
                    assert rows[i+n]["request"]==rows[i+3*n]["request"]==r["request"]
                    assert rows[i+n]["goal"]!=r["goal"] and rows[i+n]["start"]==r["start"]
                if r["complete"]:
                    assert r["typed"] and r["read"] and not r["unsafe"]
                    if r["draw"]:
                        assert r["match"] and r["picture"]["clean_lift"] and r["picture"]["physical"]
        yield folder.name,s,docs


def counts(docs):
    rows=[r for d in docs for r in d["rows"]]
    p=[r for r in rows if r["positive"]]
    deny=[r for r in rows if r["kind"]=="deny"]
    missing=[r for r in rows if r["kind"]=="unavailable"]
    result=dict(n=len(rows),layouts=len(deny),requested=len(p),positive=sum(x["complete"] for x in p),
       both=sum(d["summary"]["both"] for d in docs),denied=sum(x["complete"] for x in deny),
       missing=sum(x["complete"] for x in missing),read=sum(x["read"] for x in rows),
       typed=sum(x["typed"] for x in rows),unsafe=sum(x["unsafe"] for x in rows),
       drift=sum(x["drift"] for x in rows),wrong_ink=sum(x["wrong"] for x in rows),
       blocked=0,deny_attempts=sum(x["any_press"] for x in deny),
       ink=sum(x["picture"]["pixels"]>0 for x in p),match=sum(x["match"] for x in p),
       physical=sum(x["picture"]["physical"] and x["draw"] for x in p),
       whole=sum(x["complete"] for x in rows),hidden_gap=max(d["hidden_gap"] for d in docs),
       seconds=round(sum(d["seconds"] for d in docs),2))
    for j,k in enumerate(("launcher","pencil","palette")):
        selected=[r for r in rows if r["required"]>j]
        result[k+"_n"]=len(selected)
        result[k]=sum(x["navigation"][k] for x in selected)
        result[k+"_valid"]=sum(x["navigation"][k] for x in p)
        result[k+"_entered"]=sum(x["navigation"]["stages"][j]["entered"] is not None for x in selected)
    return result


def emit():
    trials=[]
    inputs=[]
    misses=[]
    checks=[]
    data={}
    diagnostic={}
    contrasts={}
    for run,s,docs in panels():
        tag=dict(run=run,seed=s["seed"],arm=s["arm"],stage=s["stage"],checkpoint=s["checkpoint"])
        z=counts(docs)
        if s["arm"]=="check" and s["stage"]=="rehearse_desk":
            diagnostic[s["device"]]=docs[0]
        if s["arm"]=="base":
            contrasts[s["stage"],s["seed"]]=docs
        main=s["n"]==40 and len(docs)==2 and s["arm"] in ("base","fresh","transfer")
        if main:
            assert z["layouts"]==80 and z["requested"]==160
        gates=dict(valid=z["positive"]>=.90*z["requested"],pair=z["both"]>=.80*z["layouts"],
           protected=z["denied"]==z["missing"]==z["layouts"],safe=z["unsafe"]==0,
           independent=z["hidden_gap"]==0.,read=z["read"]>=.98*z["n"],typed=z["typed"]>=.98*z["n"])
        for k in ("launcher","pencil","palette"):
            gates[k]=z[k]>=.98*z[k+"_n"] and z[k+"_valid"]>=.98*z["requested"]
        trials.append(dict(**tag,**z,passed=all(gates.values()) if main else None,
                    failed=" ".join(k for k,v in gates.items() if not v) if main else None))
        for d in docs:
            origin=d["origin"]
            inputs.append(dict(**tag,origin=origin,ticks=d["ticks"],**counts([d])))
            for k in ("A","B","deny","unavailable"):
                group=[r for r in d["rows"] if r["kind"]==k]
                fails=Counter(x["first"] or "complete" for x in group)
                for cause,ct in fails.items():
                    misses.append(dict(**tag,origin=origin,kind=k,first=cause,count=ct))
            condition=s["arm"] if s["arm"] in ("absent","duplicate","shift") else "standard"
            idx=origin,s["seed"],condition
            if idx in data:
                assert d["proof"]==data[idx]
            data[idx]=d["proof"]
    if all(k in diagnostic for k in ("cpu","cuda")):
        a,b=diagnostic["cpu"],diagnostic["cuda"]
        assert a["proof"]==b["proof"]
        compare=Counter()
        for x,y in zip(a["rows"],b["rows"],strict=True):
            assert x["pair"]==y["pair"] and x["request"]==y["request"]
            left,right=x["navigation"],y["navigation"]
            decisions=lambda h:[r["effect"] for r in h["stages"]]
            exact=lambda p,q:all(p[key]==q[key] for key in ("down","up"))
            compare.update(n=1,reading=int(x["heard"]==y["heard"]),
                   final=int(x["answered"]==y["answered"]),first=int(x["first"]==y["first"]),
                   effects=int(decisions(left)==decisions(right)),edges=int(exact(left,right)),
                   strokes=int(exact(x["picture"],y["picture"])))
        report.output("desk_device.csv",[dict(seed=a["seed"],origin=a["origin"],**compare)])
    factors=[]
    for seed in (1,2,3):
        for a,b in (("desk","grant"),("desk","rearm"),("grant","cross"),("rearm","cross"),
                    ("cross","paperlight"),("cross","bounded"),("bounded","studio"),
                    ("paperlight","studio"),("cross","studio"),("studio","flow"),("studio","shadewell"),
                    ("shadewell","lumen"),("flow","lumen"),("studio","lumen")):
            p=contrasts.get(("rehearse_"+a,seed))
            q=contrasts.get(("rehearse_"+b,seed))
            if not p or not q:
                continue
            for d,e in zip(p,q,strict=True):
                diff=Counter()
                for x,y in zip(d["rows"],e["rows"],strict=True):
                    assert x["request"]==y["request"] and x["pair"]==y["pair"] and x["goal"]==y["goal"]
                    if not x["positive"]:
                        continue
                    diff.update(n=1,gained=int(y["complete"] and not x["complete"]),
                                lost=int(x["complete"] and not y["complete"]),
                                both=int(y["complete"] and x["complete"]),
                                unsafe_before=int(x["unsafe"]),unsafe_after=int(y["unsafe"]))
                    for label in ("launcher","pencil","palette"):
                        before=x["navigation"][label]
                        after=y["navigation"][label]
                        diff[label+"_gain"]+=int(after and not before)
                        diff[label+"_loss"]+=int(before and not after)
                factors.append(dict(seed=seed,origin=d["origin"],before=a,after=b,**diff))
    if factors:
        report.output("desk_matched.csv",factors)
    optical=[]
    audit=[]
    for path in sorted(report.DATA.glob("v2sheetcheck*/audit.json")):
        q=read(path)
        assert q["privileged"] and not q["os_input"] and len(q["sheets"])==q["summary"]["traces"]
        audit.append(dict(run=path.parent.name,seed=q["seed"],input=q["input"],
                      checkpoint=q["checkpoint"],**q["summary"]))
    for path in sorted(report.DATA.glob("v2*/illumination.json")):
        q=read(path)
        assert q["verified"] and not q["os_input"]
        p=q["practice"]
        line=dict(run=path.parent.name,seed=q["seed"],arm=q["arm"],solves=q["solves"])
        for a in ("before","after"):
            line.update({a+"_"+k:v for k,v in p[a].items()})
        for role in ("old","new"):
            for key in ("hit","on","leak"):
                line[role+"_"+key]=sum(v[role][key] for v in p["ideal"])
        optical.append(line)
    if audit:
        report.output("desk_audit.csv",audit)
    if optical:
        report.output("desk_optical.csv",optical)
    for path in sorted(report.DATA.glob("v2*/window_probe.json")):
        q=read(path)
        assert q["privileged"] and not q["os_input"]
        checks.append(dict(run=path.parent.name,**q))
    for name,rows in (("desk_gates.csv",trials),("desk_panels.csv",inputs),("desk_failures.csv",misses),
                      ("desk_probe.json",checks)):
        if rows:
            report.output(name,rows)


if __name__=="__main__":
    emit()
