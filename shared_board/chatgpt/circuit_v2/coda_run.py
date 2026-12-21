"""CODA. One actor can consult its own first line. Replays only in a closed simulator."""
import argparse
import sys
import time
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from coda_fit import restore,ARMS,SEAL,MODELS,sig,read,save,digest
from coda_cases import COUNTS
from lookback_run import (record,segment,checkpoint,restore_state,fingerprint,replay,first,confidence,
                          trace,visible,scene,THRESHOLD,LIMIT)
from notepad_run import MOTION,QUIET,EDITOR

STAGES=tuple(COUNTS)
FILES=("own","exchange","blank")


def sources():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
       ("coda_run","lookback_run","notepad_desk","notepad_run","notepad_cell","afterimage_cell",
        "bookplate_run","bookplate_world","bookplate_cell","keyway_cell","ribbon_screen")}


def configuration(base,training,lesson):
    return dict(arm=base["arm"],seed=base["seed"],lesson=lesson,setup=sig(base),fit=sig(training),
            threshold=THRESHOLD,limit=LIMIT,motion=MOTION,quiet=QUIET,editor=EDITOR,
            code=sources(),seal=SEAL,stages=COUNTS)


def filename(p,j):
    return p/("after%02d.pt"%j)


def start(p,actor,bank,row,cfg):
    j=row["index"]
    stem="first%02d"%j
    target=p/(stem+".json")
    if not target.exists():
        t=time.monotonic()
        steps={}
        end,doc=segment(steps,actor,bank,row,"write","write",None,"")
        log=record(p,stem,steps)
        active=log["entries"]["write"]
        saved=checkpoint(filename(p,j),end) if end else ""
        save(target,dict(settings=sig(cfg),j=j,**log,saved=saved,paper=sig(doc),
             correct=int(bool(end and active["opened"]==0 and active["submitted"]
                           and not active["wrong"] and doc==row["start"])),seconds=time.monotonic()-t))
    data=read(target)
    assert data["settings"]==sig(cfg) and data["j"]==j
    assert data["actions"]==digest(p/(stem+".npz")) and data["answers"]==digest(p/(stem+".private"))
    entry=data["entries"]["write"]
    doc=read(p/(stem+".private"))["write"] if entry["opened"]==0 and entry["submitted"] else ""
    assert sig(doc)==data["paper"] and bool(entry["complete"])==bool(data["saved"])
    if not data["saved"]:
        return None,doc,digest(target)
    assert digest(filename(p,j))==data["saved"]
    loaded=restore_state(filename(p,j))
    assert fingerprint(loaded[0])==entry["review"]
    return loaded,doc,digest(target)


def branch(steps,actor,bank,row,tag,part,value,carry,doc):
    if carry is None:
        return None,doc
    # Share the exact owner request and interface across the two kinds
    # of interlude. The only edited stimulus is the content of that message.
    modified=dict(row)
    modified[part]=value
    before=fingerprint(carry[0])
    result=segment(steps,actor,bank,modified,tag,part,replay(carry),doc)
    assert fingerprint(carry[0])==before and steps[tag][0]["before"]==before
    return result


def interrupted(steps,actor,bank,row,carry,doc):
    later,page=branch(steps,actor,bank,row,"aside","edit",row["aside"],carry,doc)
    branch(steps,actor,bank,row,"own","check",row["check"],later,page)
    return later,page


def prefix(steps):
    if "own" not in steps:
        return dict(ticks=0,motion="")
    row,moves,_=steps["own"]
    k=row["appeared"]
    stop=k if k>=0 else len(moves)
    # Up to and including the movement which first reveals the file.
    for name in FILES[1:]:
        alt,u,_=steps[name]
        assert alt["appeared"]==k and alt["visible"]==row["visible"]
        assert row["first"]==alt["first"] and alt["initial"]==row["initial"]
        assert np.array_equal(moves[:stop],u[:stop])
        if k<0:
            assert np.array_equal(moves,u) and row["output"]==alt["output"]
    return dict(ticks=stop,motion=trace(moves[:stop]))


def diagnostic(actor,bank,row,carry,doc,twin,expected):
    # A frozen scorer can read the pre-menu spelling currents. These
    # counterfactuals are never given to the isolated actor.
    state=first(actor,bank,row,replay(carry),doc,"check")
    if state.first<0:
        return {}
    h=state.page.language
    result=dict(route=state.first,immediate=confidence(actor,h,expected))
    for key,paper,want in (("own",doc,expected),("exchange",twin,row["other"])):
        try:
            raw=visible(actor,bank,scene(row,"check"),paper,True)
            level,v=actor.net.scan(raw,h,True)
        except ValueError as ex:
            if str(ex)!="unsupported word count":
                raise
            continue
        use=int(level.argmax()) if float(level.max())>=THRESHOLD else 2
        result[key]=dict(choice=use,**confidence(actor,v,want))
    return result


def run_visit(p,actor,bank,cfg,rows,j):
    r,s=rows[j],rows[j^1]
    carry,doc,home=start(p,actor,bank,r,cfg)
    _,twin,foreign=start(p,actor,bank,s,cfg)
    name="turn%02d"%j
    path=p/(name+".json")
    if not path.exists():
        t=time.monotonic()
        steps={}
        branch(steps,actor,bank,r,"direct","check",r["check"],carry,doc)
        branch(steps,actor,bank,r,"chat","read",r["reply"],carry,doc)
        branch(steps,actor,bank,r,"quiet","quiet",r["quiet"],carry,doc)
        fixed,current=branch(steps,actor,bank,r,"change","edit",r["change"],carry,doc)
        branch(steps,actor,bank,r,"changed","check",r["check"],fixed,current)
        later,page=interrupted(steps,actor,bank,r,carry,doc)
        for label,other in zip(FILES[1:],(twin,""),strict=True):
            branch(steps,actor,bank,r,label,"check",r["check"],later,other)
        evidence=prefix(steps)
        probe={}
        for label,state,paper,want in (("direct",carry,doc,r["end"]),("own",later,page,r["end"]),
                                        ("changed",fixed,current,r["replacement"])):
            if state is not None:
                info=diagnostic(actor,bank,dict(r,other=s["end"]),state,paper,twin,want)
                if info:
                    assert info["route"]==steps[label][0]["first"]
                    probe[label]=info
        log=record(p,name,steps)
        save(path,dict(settings=sig(cfg),j=j,start=home,twin=foreign,**log,
                  prefix=evidence,diagnosis=probe,seconds=time.monotonic()-t))
    rec=read(path)
    assert rec["settings"]==sig(cfg) and rec["j"]==j and rec["start"]==home and rec["twin"]==foreign
    return digest(path)


def old_control(p,actor,bank,cfg,r):
    j=r["index"]
    name="old%02d"%j
    path=p/(name+".json")
    if not path.exists():
        t=time.monotonic()
        steps={}
        state=None
        doc=""
        for part in ("intro","write","edit"):
            state,doc=segment(steps,actor,bank,r,part,part,state,doc)
            if state is None:
                break
        if state is not None:
            segment(steps,actor,bank,r,"check","check",replay(state),doc)
            segment(steps,actor,bank,r,"own","read",replay(state),doc)
        segment(steps,actor,bank,r,"quiet","quiet",None,"")
        save(path,dict(settings=sig(cfg),j=j,**record(p,name,steps),seconds=time.monotonic()-t))
    assert read(path)["settings"]==sig(cfg)
    return digest(path)


def verify(p,cfg,actor,bank,row):
    j=row["index"]
    name="turn%02d"%j
    expected=read(p/(name+".json"))
    assert expected["settings"]==sig(cfg)
    carry,doc,home=start(p,actor,bank,row,cfg)
    assert expected["start"]==home
    saved=read(p/(name+".private"))
    assert expected["answers"]==digest(p/(name+".private"))
    assert expected["actions"]==digest(p/(name+".npz"))
    steps={}
    interrupted(steps,actor,bank,row,carry,doc)
    assert set(steps)==set(expected["entries"]).intersection(("aside","own"))
    with np.load(p/(name+".npz"),allow_pickle=False) as waves:
        for k,(entry,moves,text) in steps.items():
            assert saved[k]==text and expected["entries"][k]==entry and np.array_equal(waves[k],moves)
    return dict(start=home,turn=digest(p/(name+".json")),restored=int(carry is not None),
              repeated=int("own" in steps),ticks=sum(len(v[1]) for v in steps.values()))


@torch.no_grad()
def run(h,arm,i,lesson,test):
    home,actor,bank,base,fit,tests,old=restore(h,arm,i,lesson)
    out=home/"desk"
    out.mkdir(exist_ok=True)
    cfg=configuration(base,fit,lesson)
    save(out/"settings.json",cfg)
    proof={}
    if test:
        prior=read(out/"result.json")
        assert prior["settings"]==sig(cfg)
        for stage,rows in tests.items():
            for j,r in enumerate(rows):
                rec=verify(out/stage,cfg,actor,bank,r)
                assert rec["turn"]==prior["proof"][stage+str(j)]
                proof[stage+str(j)]=rec
        save(out/"restart.json",dict(settings=sig(cfg),result=digest(out/"result.json"),proof=proof))
        print(arm,i,lesson,"restart",len(proof),sum(v["repeated"] for v in proof.values()),flush=True)
        return
    for stage,rows in tests.items():
        p=out/stage
        p.mkdir(exist_ok=True)
        for r in rows:
            start(p,actor,bank,r,cfg)
        print(arm,i,lesson,stage,"starts",sum(read(f)["correct"] for f in p.glob("first*.json")),flush=True)
        for j in range(len(rows)):
            proof[stage+str(j)]=run_visit(p,actor,bank,cfg,rows,j)
            if j%6==5:
                print(arm,i,lesson,stage,j+1,flush=True)
    p=out/"earlier"
    p.mkdir(exist_ok=True)
    for j,r in enumerate(old):
        proof["old"+str(j)]=old_control(p,actor,bank,cfg,r)
    save(out/"result.json",dict(settings=sig(cfg),proof=proof))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("lesson",choices=ARMS)
    cli.add_argument("--restart",action="store_true")
    a=cli.parse_args()
    run(a.root,a.arm,a.seed,a.lesson,a.restart)
