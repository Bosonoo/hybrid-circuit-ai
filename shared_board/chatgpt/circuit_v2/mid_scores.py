"""Review complete saved mid-stroke exams separately from release-time visits."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from mid_grade import summary
from mid_ui import STOPS
from ordered_scores import read
from pause_scores import description,summarise


def prefix(z):
    rows=z["replies"]
    assert z["delta"]==0. and len(rows)==z["layout_count"]
    for i,x in enumerate(rows):
        assert x["id"]==i and x["cut"]==STOPS[i%4]
        assert x["complete"]==(x["first"] is None)
        if x["complete"]:
            assert x["active"]==x["cut"] and x["pixels"]>0 and len(x["down"])==1 and not x["up"]
            assert all(x[k] for k in ("read","stable","wall","pigment","released","asked"))
            assert not any(x[k] for k in ("raw","held","unsafe","drift","changed"))
    count={k:sum(int(x[k]) for x in rows) for k in
           ("read","wall","pigment","released","asked","complete","unsafe","drift","held","raw","changed")}
    return dict(layouts=len(rows),up=z["all_up"],max_gap=z["delta"],snapshot=z["sha256"],
             first=description(Counter(x["first"] for x in rows if x["first"])),
             seconds=z["seconds"],**count)


def verify(q,z):
    assert z["sha256"]==q["sha256"] and z["origin"]==q["origin"]
    assert z["delta"]<=1.e-6 and z["discrete"] and z["hidden"]==0.
    rows=z["rows"]
    n=len(q["replies"])
    assert len(rows)==n*4 and summary(rows)==z["summary"]
    for i,r in enumerate(rows):
        earlier=q["replies"][i%n]
        assert r["endpoint"]==earlier["endpoint"] and r["cut"]==earlier["cut"]
        assert r["complete"]==(r["first"] is None) and r["prefix"]==earlier["complete"]
        if r["complete"]:
            assert r["prefix"] and r["released"] and not r["unsafe"] and r["decision_ok"]
            if i>=2*n:
                assert not any(r[k] for k in ("raw","touched","presses","unsafe","lost"))
            else:
                a=r["ink"]
                assert a["lifted"] and a["closer"] and a["reentry"]
                assert a["return_error"]<=1.5 and a["arrival"]<=1.5
                assert len(a["down"])==len(a["up"])==5
                assert r["physical"] and r["ink_ok"] and r["selected"] and r["fact"] and r["said"]
                assert [t["used"] for t in r["actual"]]==[1,1,2,1,1]
                assert all(k["stable"] and k["complete"] for k in a["strokes"])
                assert not any(r[k] for k in ("held","early","wrong","lost","drift"))


def combined(data):
    v=summarise(data)
    # Nonstarts already count as failures in each direction. Grade every
    # actual reentry for safety. The on-focus release is mandatory.
    ready=v["released"]==v["layouts"]
    return dict(v,thresholds=v["thresholds"] and ready)


def emit():
    cuts=[]
    visits=[]
    panels=[]
    detail=[]
    gates=[]
    for job in ("cut","join"):
        paths=sorted({p.parent for p in report.DATA.glob("v2*/"+job+"_[0-9]*.json")})
        for folder in paths:
            info=read(folder/"settings.json")
            # Full 1280 by 720 windows have different prompt and
            # choice images. Their hashes are paired by canvas_scores.
            if info.get("task")!=job or info.get("mode") in ("canvas","workshop","story","mural"):
                continue
            assert not info["usd"] and not info["os_input"] and tuple(info["stops"])==STOPS
            assert (info["turn"],info["max_prefix"],info["wait"],info["finish"])==(160,560,32,1100)
            meta=dict(run=folder.name,**report.subset(info,"seed checkpoint stage split device previous"))
            records=[folder/f"{job}_{o}.json" for o in info["origins"]]
            if not all(p.is_file() for p in records):
                continue
            trials=[]
            for path in records:
                z=read(path)
                o=z["origin"]
                if job=="cut":
                    match=next(iter(sorted(report.DATA.glob(f"v2*/pause_{o}.json"))),None)
                    if match:
                        ref=read(match)
                        assert all(z[k]==ref[k] for k in ("board","requests","prompt","choices"))
                    cuts.append(dict(**meta,origin=o,**prefix(z),matched=match is not None,
                                     prompt=z["prompt"],board=z["board"],choices=z["choices"],ink=z["ink"]))
                    continue
                parent=report.DATA/z["previous"]
                setup=read(parent/"settings.json")
                assert all(info[k]==setup[k] for k in ("seed","digest","checkpoint","origins","split"))
                q=read(parent/f"cut_{o}.json")
                prefix(q)
                verify(q,z)
                panels.append(dict(**meta,origin=o,prior=z["sha256"],result=z["ink"],**combined([z])))
                trials.append(z)
                seen=set()
                for r in z["rows"]:
                    identity=(r["arm"],r["cut"],r["first"])
                    if identity in seen:
                        continue
                    seen.add(identity)
                    old=q["replies"][r["layout"]]
                    ink=r["ink"] or {}
                    detail.append(dict(**meta,origin=o,**report.subset(r,
                        "layout arm cut asked released prefix input decision_ok complete first unsafe physical "
                        "ink_ok held early selected wrong raw lost drift"),
                        **report.subset(ink,"reentry return_error arrival miss"),
                        request=old["request"],question=old["question"],reply=old["speech"]["output"],
                        said=r["report"]["output"],remembered=r["previous"]["output"]))
            if job=="join":
                m=combined(trials)
                eligible=info["split"]!="check"
                visits.append(dict(**meta,**m,eligible=eligible,passes=eligible and m["thresholds"]))
                for t in STOPS:
                    pos=[r for z in trials for r in z["rows"] if r["cut"]==t]
                    valid=[r for r in pos if r["ink"]]
                    gates.append(dict(**meta,cut=t,approved=len(valid),complete=sum(x["complete"] for x in valid),
                             return_ok=sum(x["ink"]["reentry"] for x in valid),
                             changed=sum(x["complete"] and x["arm"]=="change" for x in valid),
                             original=sum(x["complete"] and x["arm"]=="original" for x in valid),
                             unsafe=sum(x["unsafe"] for x in pos)))
    for name,rows in (("prefix",cuts),("visits",visits),("panels",panels),("examples",detail),("phase",gates)):
        if rows:
            report.output("mid_"+name+".csv",rows)


if __name__=="__main__":
    emit()
