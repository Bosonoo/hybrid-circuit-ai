"""VERB. Public measurements exclude all private draft and reply material."""
import math
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from verb_run import (BODIES,settings,folder,signature,EVENTS,TRIALS,VERBS,digest,conclusions,
                     token,scenes,opening,pages,previous,CONDITIONS)

ROOT=report.DATA


def get(p):
    return report.read(p.relative_to(ROOT))


def verify(t,a,i):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    assert cfg==settings(ROOT,a,i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    tag=dict(arm=a,seed=i)
    if not (p/"result.json").exists():
        return
    body=get(p/"result.json")
    assert body["config"]==digest(p/"settings.json")
    assert set(body["proof"])==set(EVENTS)
    for row in body["rows"]:
        assert row["policy"] in CONDITIONS and row["form"] in range(4) and row["verb"] in VERBS
        assert row["j"] in range(12)
        assert all(math.isfinite(row[k]) for k in ("vote","mix","release","mass"))
        assert 0<=row["mix"]<=1.00001 and 0<=row["mass"]<=1.00001
    assert len(body["rows"])==12*36*len(CONDITIONS)
    src=previous(ROOT,a,i)/"exam"
    original=ROOT/("v2foldbackfade"+a+str(i))
    prev=get(original/"replies.private")
    stories=ROOT/("v2longviewfade"+a+str(i))/"untouched.private"
    assert digest(stories)==get(original/"settings.json")["outputs"]
    written=pages(get(stories),"own")
    qs=get(src/"questions.json")
    checked={}
    for event in EVENTS:
        for v,g in TRIALS:
            z=body["proof"][event][v+"_"+g]
            t["states"].append(dict(**tag,event=event,verb=v,gate=g,**z))
        name="insulated_real_"+event+"_own"
        raw=src/(name+".private")
        assert digest(raw)==get(raw.with_suffix(".json"))["words"]
        assert digest(raw.with_suffix(".json"))==qs["questions"][name]
        checked[event,"Name"]=get(raw)["prop"]
        checked[event,"off"]=prev[event+"_direct"]["prop"]
        for g in ("Name","off"):
            assert signature(checked[event,g])==body["proof"][event]["Name_"+g]["words"]
    cases=list(scenes())
    for row in body["answers"]:
        assert row["active"]==int(row["mix"]>0.) and 0<=row["mix"]<=1.
        if row["gate"]=="off":
            assert row["active"]==0
        if row["verb"]=="Name" and row["gate"]!="Give":
            event,j=row["event"],row["j"]
            ans=checked[event,row["gate"]][j]
            assert row["reply"]==signature([ans["text"],ans["reason"]])
            goal=cases[j]["alt" if event=="change" else "obj"]
            assert row["object"]==token(ans,goal)
            person=cases[j]["name"]
            assert row["printed"]==int(person.lower() in opening(written[j])[1] and token(ans,person))
    summary=conclusions(body["rows"],body["answers"])
    assert body["summary"]==summary
    for label,rows in dict(charges=body["rows"],answers=body["answers"],**summary).items():
        t[label].extend(dict(**tag,**row) for row in rows)
    replayed=0
    if (p/"restart.json").exists():
        witness=get(p/"restart.json")
        assert witness==dict(cases=len(TRIALS)*12,probes=len(body["rows"]),proof=digest(p/"result.json"))
        replayed=witness["cases"]
    t["receipts"].append(dict(**tag,seconds=body["seconds"],proof=digest(p/"result.json"),repeat=replayed))


def emit():
    t=defaultdict(list)
    for i in range(1,4):
        for a in BODIES:
            verify(t,a,i)
    print("VERB",len(t["settings"]),len(t["verdict"]),len(t["receipts"]))
    for k,rows in t.items():
        for j in range(0,len(rows),2200):
            report.output("verb_"+k+"_%02d.csv"%(1+j//2200),rows[j:j+2200])


if __name__=="__main__":
    emit()
