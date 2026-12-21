"""SIDETRACK. Verify private responses and emit only numerical tables and fingerprints."""
from pathlib import Path
from collections import defaultdict
import sys
import math
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from sidetrack_run import (parent,read,settings,folder,restore,MODELS,choices,decide,line,ARMS,
             COUNT,REPLAY,SETS,EVENTS,VARIANTS,VIEWS,OBJECTS,ENDS,stream,material,sig,digest)
from sidetrack_measure import sum_up
from sidetrack_review import contract,archived

HOME=report.DATA


def get(p):
    return report.read(p.relative_to(HOME))


def answer(x,goal):
    assert x["route"]==decide(x["menu"])
    assert x["exact"]==int(bool(x["ended"] and goal and sig(goal)==x["text"]))
    assert 1<=x["length"]<=12
    assert x["ended"] or x["length"]==12
    return {k:v for k,v in x.items() if k!="menu"}


def record(t,tag,x,r,j,earlier):
    o=x["opened"]
    idx=j if tag["panel"]=="earlier" else COUNT+j
    assert o["source"]==sig(r) and o["draw"]==stream("fresh",tag["seed"],idx)
    if earlier:
        assert earlier["start"]==o
    assert o["route0"]==decide(o["menu0"])
    valid=o["accepted"]
    assert valid==int(bool(o["exact"] and o["route0"]==0 and o["observed"]))
    k=o["item"]
    want=""
    if k>=0:
        assert o["exact"] and o["ended"] and o["answer"]==sig(r["hero"]+" found the "+OBJECTS[k]+".")
        want=line(r,k) if valid else ""
    meta=dict(**tag,j=j)
    t["starts"].append(dict(**meta,other_bits=x["alternatives"],held=x["trace"],
                        **{u:v for u,v in o.items() if u!="menu0"}))
    assert set(x["events"])==set(EVENTS)
    for ev,d in x["events"].items():
        goal=r["changed"]+ENDS[r["second"]] if ev=="change" else want
        row=dict(**meta,event=ev)
        assert d["form"]==sig(r["check"]) and d["same_query"]==int(ev!="now")
        assert bool(d["warning"])==(ev!="now")
        assert set(d["bodies"])==set(VARIANTS)
        assert set(d["views"])==set(VIEWS if valid else ())
        original=d["bodies"]["original"]
        if earlier and ev!="pause":
            ref=earlier["choices"][{"now":0,"aside":2,"change":3}[ev]]
            assert ref["direct"]==original["forecast"]
            if valid:
                assert ref["views"]==[d["views"][k] for k in ("own","exchange")]
        if ev=="now":
            assert d["changed"]==0 and d["carry_changes"]==0
        assert 0<=d["changed"]<=192 and 0<=d["carry_changes"]<=192
        t["audit"].append(dict(**row,read_changed=d["changed"],after_equal=d["same_query"],
                         revised=d["carry_changes"],before=d["prior"],request=d["form"]))
        for a,proposal in d["bodies"].items():
            assert proposal["context"]==original["context"] and proposal["menu"]==original["menu"]
            if ev=="now":
                assert proposal==original
            check=proposal["forecast"]
            assert check["menu"]==proposal["menu"]
            measures=proposal["confidence"]
            assert len(measures)==9 and all(math.isfinite(v) for v in measures)
            t["raw"].append(dict(**row,variant=a,**answer(check,goal),
                  **{"s"+str(j):v for j,v in enumerate(measures)}))
        for stage,trial in d["views"].items():
            if stage=="blank":
                assert trial["route"]==decide(trial["menu"])
                t["blank"].append(dict(**row,chosen=trial["route"],stamp=trial["state"]))
            else:
                requested=goal if ev=="change" or stage=="own" else line(r,(k+1)%len(OBJECTS))
                t["paper"].append(dict(**row,source=stage,**answer(trial,requested)))


def check(t,a,i,cases,deck):
    root=folder(HOME,a,i)
    dest=root/"settings.json"
    if not dest.is_file():
        return
    cfg=get(dest)
    tag=dict(arm=a,seed=i)
    assert cfg==settings(HOME,a,i,deck)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    reviewed=(root/"review.json").is_file()
    if reviewed:
        assert get(root/"review.json")==contract(cfg)
        t["repairs"].append(dict(**tag,**contract(cfg),receipt=digest(root/"review.json")))
    prev=parent(HOME,a,i)
    previous=prev/"exam"/"fresh"
    src=get(previous/"choices.json")["receipts"]
    models={k:restore(prev,k,read(prev/"settings.json")) for k in ARMS}
    finished={}
    verified=0
    if (root/"restart.json").exists():
        proof=get(root/"restart.json")
        assert proof==dict(checked=2*len(REPLAY),sha=digest(root/"result.json"))
        verified=proof["checked"]
    for panel in SETS:
        focus=dict(**tag,panel=panel)
        out=root/panel
        refs=[]
        examples=[]
        for j,q in enumerate(cases[panel]):
            path=out/("case%02d.json"%j)
            if not path.is_file():
                assert not (out/"choices.json").exists() and not verified
                return
            trial=get(path)
            assert trial["setup"]==sig(cfg) and trial["case"]==sig(q) and trial["index"]==j+COUNT*int(panel=="new")
            refs.append(digest(path))
            earlier=None
            if panel=="earlier":
                assert digest(previous/path.name)==src[j]
                earlier=get(previous/path.name)["tree"]
                if reviewed:
                    earlier,facts=archived(earlier,q)
                    t["labels"].extend(dict(**focus,j=j,**v) for v in facts)
            record(t,focus,trial["record"],q,j,earlier)
            examples.append(trial["record"])
            t["receipts"].append(dict(**focus,j=j,sec=trial["seconds"],stage=trial["index"],proof=refs[-1]))
        final=out/"choices.json"
        if not final.exists():
            assert not verified
            return
        doc=get(final)
        assert doc==dict(setup=sig(cfg),hashes=refs,outputs=choices(examples,models))
        results=sum_up(examples,doc["outputs"])
        finished[panel]=digest(final)
        for table,rows in results.items():
            for row in rows:
                t[table].append(dict(**focus,**row))
    if (root/"result.json").exists():
        assert get(root/"result.json")==finished
        t["checks"].append(dict(**tag,proof=digest(root/"result.json"),replay=verified,**finished))


@torch.inference_mode()
def emit():
    if not any(HOME.glob("v2sidetrack*/settings.json")):
        return
    panels,keys=material(HOME)
    t=defaultdict(list)
    for i in range(1,4):
        for a in MODELS:
            check(t,a,i,panels,keys)
    print("SIDETRACK",len(t["starts"]),len(t["verdict"]),len(t["checks"]))
    for key,rows in t.items():
        n=950 if key in ("raw","paper","starts") else 1700
        for j in range(0,len(rows),n):
            report.output("sidetrack_"+key+"_%02d.csv"%(1+j//n),rows[j:j+n])


if __name__=="__main__":
    emit()
