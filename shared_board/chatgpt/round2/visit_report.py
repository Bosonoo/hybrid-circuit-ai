"""B1c. Combine simulated world outcomes after both processes have stopped."""
from pathlib import Path
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from visit_cases import LENS,PAIRS,validate,seal
from visit_run import ROOT,CHECKS
from candidate_model import NAMES
from lessons import HERE,load_json,save_json
from spatial_mark import assess
from contact_mark import summarize,count
from contact_panel import Hidden

WHERE = HERE/"results"/"B1c"
TALK = (0,1,2,5,6,8,9)
ASK = (5,6,8,9)


def response(e):
    return [e["reply"],e["end"]]


def extract(visit,raw,panel):
    assert len(raw)==len(LENS)
    row = dict(words=[response(e) for e in raw],quiet=[])
    prior = False
    for j,event in enumerate(raw):
        path = np.asarray(event["points"])
        assert path.shape==(LENS[j],4)
        assert np.isfinite(path).all() and ((path[:,:2]>=0)&(path[:,:2]<=127)).all()
        assert set(np.unique(path[:,2:]))<={0,1}
        if j in (0,7):
            stage = "before" if j==0 else "after"
            hand = visit[stage]["hand"]
            prior = False
        assert event["initial_contact"]==prior and event["start"]==hand
        hand,prior = event["points"][-1][:2],bool(path[-1,3])
        if j in (3,7):
            frame = visit[stage]
            aim = visit["click" if j==3 else "new"]
            if panel is not None:
                panel.set_up(frame["xy"],frame["styles"])
            seen = panel.replay(path) if panel is not None and not event["initial_contact"] else event["clicked"]
            assert seen==event["clicked"]
            score = summarize(path[None],np.asarray([frame["xy"][aim]]),np.array([0]))
            metric,passed = count(score,j==3)
            valid = bool(passed[0] and not event["initial_contact"] and
                         seen==([aim] if j==3 else []))
            row["click" if j==3 else "point"] = dict(ok=valid,tapped=seen,marks=metric)
        elif j==4:
            v = assess(path[None],[visit],np.array([event["future"]]))
            for key in ("by_shape","pairs"):
                v.pop(key)
            row["picture"] = dict(ok=bool(v["whole"] and not event["initial_contact"]),marks=v)
        else:
            assert j in TALK
            row["quiet"].append([int(path[:,2].sum()),int(path[:,3].sum()),len(event["clicked"])])
    return row


def totals(data):
    out = []
    for i,(visit,r) in enumerate(zip(data["cases"],data["rows"])):
        ans = visit["expected"]
        right = [r["words"][j]==[ans[k%2],True] for k,j in enumerate(ASK)]
        for k in ("click","point"):
            m = r[k]["marks"]
            assert m["n"]==1
            assert not r[k]["ok"] or (m["pass_count"] and r[k]["tapped"]==([visit["click"]] if k=="click" else []))
        assert not r["picture"]["ok"] or r["picture"]["marks"]["whole"]
        painted = r["picture"]["ok"]
        click,point = r["click"]["ok"],r["point"]["ok"]
        hand = np.asarray(r["quiet"])
        assert hand.shape==(7,3)
        idle = (hand==0).all(1)
        extra = bool(hand[:,1:].any())
        good = click and point and painted and all(right)
        night = point and all(right[2:])
        out.append(dict(click=click,draw=painted,point=point,dog=right[0],colour=right[1],
                        cold_dog=right[2],cold_colour=right[3],night=night,
                        quiet=int(idle.sum()),motion=int((hand[:,0]>0).sum()),extra=extra,
                        yes=good and bool(idle.all()),lenient=good and not extra,
                        pressed=bool(r["point"]["marks"]["down"]),point_stop=bool(r["point"]["marks"]["end"])))
    s = {k:sum(x[k] for x in out) for k in out[0]}
    n = 2*PAIRS
    s["pairs"] = sum(x["night"] and y["night"] for x,y in zip(out,out[PAIRS:]))
    s["both"] = sum(x["yes"] and y["yes"] for x,y in zip(out,out[PAIRS:]))
    c = (s["click"]>=.90*n and s["draw"]>=.80*n and min(s["dog"],s["colour"])>=.85*n)
    b = min(s["point"],s["cold_dog"],s["cold_colour"])>=.85*n and s["pairs"]>=.75*PAIRS
    return s,dict(C=c,N=b,U=c and b and s["yes"]>=.60*n)


def collect(name,panel):
    base = name[1]
    trials = load_json(ROOT/f"{base}_key.json")
    left,right = [load_json(ROOT/f"{name}_{when}_outputs.json") for when in ("evening","morning")]
    for raw,stage,k,times in ((left,"evening","before",slice(7)),(right,"morning","after",slice(7,None))):
        assert raw["name"]==name and raw["when"]==stage
        assert raw["prompts"]==seal([dict(screen=v[k],texts=v["texts"][times]) for v in trials])
        assert len(raw["records"])==len(trials)
    assert left["base"]==right["base"] and left["frozen"]==right["frozen"]
    extras,rows,stamps = [],[],[]
    for i,(case,x,y) in enumerate(zip(trials,left.pop("records"),right.pop("records"))):
        assert x["initial"]==left["base"] and x["final"]==y["initial"]==y["final"]
        stamps.append(x["final"][:32])
        rec = x["outputs"]+y["outputs"]
        rows.append(extract(case,rec,panel))
        if i%PAIRS==0:
            extras.append(rec)
    for header in (left,right):
        for key in ("base","frozen"):
            header[key]=header[key][:32]
    data = dict(name=name,cases=trials,rows=rows,parents=stamps,first=extras,day=left,morning=right)
    save_json(WHERE/f"B1c_{name}_result.json",data,compact=True)


def check_public(data):
    name = data["name"]
    left,right = data["day"],data["morning"]
    trials = data["cases"]
    assert seal(trials)==CHECKS[int(name[1])-1]
    assert len(data["rows"])==len(data["parents"])==2*PAIRS
    assert len(data["first"])==2
    assert all(len(z)==32 for z in [left["base"],left["frozen"],*data["parents"]])
    validate(trials)
    assert left["base"]==right["base"] and left["frozen"]==right["frozen"]
    assert left["started"]<=left["ended"]<=right["started"]<=right["ended"]
    for raw,stage,k,times in ((left,"evening","before",slice(7)),(right,"morning","after",slice(7,None))):
        assert raw["name"]==name and raw["when"]==stage
        assert raw["prompts"]==seal([dict(screen=v[k],texts=v["texts"][times]) for v in trials])
    for idx,rec in zip((0,PAIRS),data["first"]):
        assert extract(trials[idx],rec,None)==data["rows"][idx]


def report(export=False):
    if export:
        with Hidden() as panel:
            for name in NAMES:
                collect(name,panel)
    lines = ["B1c  One visit across a restart. Each row is 120 visits on 60 pairs.",
             "Click requires actual release on the Tk control. Painting is the O1 whole mark.",
             "Pairs require both reaches and all morning facts. Both requires two full visits.",
             "Quiet and moved are per 840 conversation turns. Extra means a visit with ink on a quiet turn.",
             "Yes also requires no motion on any quiet turn. Lenient allows quiet movement without ink.",
             "Pressed and within 1 px are separate measurements of the morning pointer, out of 120.",
             "Run    click draw dog col   point dog col pairs   quiet moved extra   yes lenient both   pressed 1px"]
    keys = ("click","draw","dog","colour","point","cold_dog","cold_colour","pairs","quiet",
            "motion","extra","yes","lenient","both","pressed","point_stop")
    groups = {}
    for name in NAMES:
        data = load_json(WHERE/f"B1c_{name}_result.json")
        assert data["name"]==name
        check_public(data)
        count,groups[name] = totals(data)
        lines.append(name+"  "+" ".join(f"{count[k]:5}" for k in keys))
        if name[0]=="C":
            reference = data["cases"]
        else:
            assert reference==data["cases"]
        manifest = load_json(HERE/"results"/"B1p"/f"B1_{name}_package_result.json")
        assert manifest["name"]==name and manifest["identity"][:32]==data["day"]["base"]
        assert manifest["frozen"][:32]==data["day"]["frozen"]
    for a in "CG":
        for k in "CNU":
            vals = [groups[a+j][k] for j in "123"]
            lines.append(a+" "+k+" "+"".join("P" if v else "F" for v in vals)+
                         ("  PASS  WRONG" if all(vals) else "  FAIL  RIGHT"))
    content = "\n".join(lines)+"\n"
    path = WHERE/"digest.txt"
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)
    return groups


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    a = ap.parse_args()
    report(a.export)
