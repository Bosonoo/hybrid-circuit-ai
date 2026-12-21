"""TELLTALE. Restore an actual printed question and exchange electrical states.

Only observed frames reach the writer. The examiner scores direct spellings on
discarded copies before any hand action. No exchange steers the active hand.
"""
import argparse
from pathlib import Path
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coda_run import (configuration,start,branch,replay,restore,read,save,digest,
                      sig,MODELS,ARMS,THRESHOLD,first,fingerprint)
from notepad_cell import split,wrap
from notepad_desk import Reading,picture,scene,propose
from lookback_scores import quiet

SIZE=24
CROSS=("bank","recent","parent")
TAGS=("direct","own","changed")
PAIR=(("own","changed"),("own","direct"))
FIELDS=("original","sham","zero",*CROSS)


def folder(h,arm,i,lesson):
    return h/("v2telltale"+arm+str(i))/lesson


def settings(root,arm,i,lesson):
    p=root/("v2coda"+arm+str(i))/lesson
    receipt=read(p/"desk"/"restart.json")
    assert receipt["result"]==digest(p/"desk"/"result.json")
    return dict(arm=arm,seed=i,lesson=lesson,kind=sig([TAGS,PAIR,CROSS]),
        test=digest(p/"desk"/"settings.json"),fit=digest(p/"result.json"),
        bundle=digest(p/"desk"/"restart.json"),pressure=THRESHOLD,cases=SIZE,
        engine=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py"))
            for k in ("telltale_run","notepad_cell","notepad_desk","coda_fit","coda_run",
                      "coda_cases","lookback_run","wholeword_cell")})


def alter(old,peer,mode):
    """Keep the complete previous hand, all index markers and speech state."""
    assert mode in FIELDS
    body,now=split(old.language)
    other,incoming=split(peer.language)
    assert now.recent.shape==(1,96) and now.bank.shape==(1,32,192)
    if mode=="parent":
        body=other
    elif mode=="recent":
        now=now._replace(recent=incoming.recent)
    elif mode=="zero":
        now=now._replace(bank=torch.zeros_like(now.bank))
    elif mode=="bank":
        now=now._replace(bank=incoming.bank)
    return old._replace(language=wrap(body,now))


def current(actor,atlas,r,old,doc,target):
    s=first(actor,atlas,r,old,doc,"check")
    assert s.first>=0
    p=s.light
    assert tuple(p.shape)==(4,) and torch.isfinite(p).all() and abs(float(p.sum())-1)<1e-5
    assert s.first==(int(p.argmax()) if p.max()>=THRESHOLD else 2)
    # No option to present paper in this branch. Supply the target for
    # grading only after the model has chosen the question and reply.
    text,stopped=propose(actor,s.page.language)
    return dict(route=s.first,menu=p.tolist(),answer=sig(text),ended=int(stopped),
                right=int(stopped and text==target),state=fingerprint(s.page))


def rerun(actor,atlas,r,prior,doc,log,src,dest):
    steps={}
    carry,page=branch(steps,actor,atlas,r,src,"edit",r[src],prior,doc)
    assert steps[src][0]==log["entries"][src]
    assert np.array_equal(steps[src][1],dest[src])
    assert steps[src][2]==dest["body"][src]
    return carry,page


def check_origin(current,d,k):
    assert current["menu"]==d["entries"][k]["initial"]
    assert current["route"]==d["entries"][k]["first"]
    prior=d["diagnosis"][k]
    assert prior["route"]==current["route"]
    want=prior["immediate"]
    for x,y in (("answer","answer"),("ended","stop"),("right","exact")):
        assert current[x]==want[y]


def equivalent(a,b,kind):
    delta=max(abs(x-y) for x,y in zip(a["menu"],b["menu"],strict=True))
    if kind=="sham":
        assert a==b
    if kind in ("bank","zero"):
        assert delta==0 and a["route"]==b["route"]
    return delta

def test(actor,atlas,r,p,turn,setup,j):
    then=time.monotonic()
    # Never reconstruct a failed opening from a correct question or label.
    base="first%02d"%j
    name="turn%02d"%j
    assert (p/(base+".json")).is_file() and digest(p/(name+".json"))==turn
    old,doc,opening=start(p,actor,atlas,r,setup)
    d=read(p/(name+".json"))
    assert d["start"]==opening and d["settings"]==sig(setup)
    assert d["actions"]==digest(p/(name+".npz"))
    assert d["answers"]==digest(p/(name+".private"))
    result=dict(j=j,opening=opening,receipt=turn,correct=read(p/(base+".json"))["correct"],
                saved=int(old is not None),same=0,quiet=0,stable=0,points={},changes={})
    if old is None:
        return result
    before=fingerprint(old[0])
    with np.load(p/(name+".npz"),allow_pickle=False) as w:
        dest={k:w[k] for k in ("aside","change")}
        dest["body"]=read(p/(name+".private"))
        later,page=rerun(actor,atlas,r,old,doc,d,"aside",dest)
        changed,edited=rerun(actor,atlas,r,old,doc,d,"change",dest)
    result["quiet"]=quiet(d["entries"]["aside"])*quiet(d["entries"]["change"])
    result["stable"]=int(page==doc==edited)
    assert fingerprint(old[0])==before
    if later is None or changed is None:
        return result
    states=dict(zip(TAGS,(old,later,changed),strict=True))
    pages=dict(zip(TAGS,(doc,page,edited),strict=True))
    targets={k:(r["replacement"] if k=="changed" else r["end"]) for k in TAGS}
    lights=[]
    for k in TAGS:
        a,xy=states[k]
        record=d["entries"][k]
        world=Reading(atlas,scene(r,"check"),r["check"],pages[k],cursor=xy)
        frame=world.frame()
        assert picture(frame)==record["visible"]
        world.content="A hidden page"
        assert np.array_equal(frame,world.frame())
        lights.append(record["visible"])
        if k not in d["diagnosis"]:
            continue
        values=current(actor,atlas,r,replay(states[k]),pages[k],targets[k])
        check_origin(values,d,k)
        result["points"][k]=values
    result["same"]=int(len(set(lights))==1)
    if not (result["correct"] and result["same"] and result["stable"] and result["quiet"]
            and len(result["points"])==3):
        return result
    result["image"]=lights[0]
    starts={k:fingerprint(s[0]) for k,s in states.items()}
    for a in TAGS:
        current_case,xy=states[a]
        reference=result["points"][a]
        variants={}
        for op in ("sham","zero"):
            page=alter(replay(current_case),current_case,op)
            condition=current(actor,atlas,r,(page,xy),doc,targets[a])
            equivalent(reference,condition,op)
            variants[op]=condition
        for b in TAGS:
            if a==b or "own" not in (a,b):
                continue
            for op in CROSS:
                page=alter(replay(current_case),states[b][0],op)
                condition=current(actor,atlas,r,(page,xy),doc,targets[a])
                equivalent(reference,condition,op)
                variants[b+"_"+op]=condition
        result["changes"][a]=variants
        assert starts=={k:fingerprint(s[0]) for k,s in states.items()}
    result["seconds"]=time.monotonic()-then
    return result


@torch.no_grad()
def run(h,arm,i,lesson):
    p,actor,atlas,cfg,fit,tests,_=restore(h,arm,i,lesson)
    p=p/"desk"
    setup=configuration(cfg,fit,lesson)
    assert read(p/"settings.json")==setup
    request=settings(h,arm,i,lesson)
    loc=folder(h,arm,i,lesson)
    loc.mkdir(parents=True,exist_ok=True)
    save(loc/"settings.json",request)
    visit=read(p/"restart.json")["proof"]
    proof={}
    assert len(tests["held"])==SIZE
    for j,r in enumerate(tests["held"]):
        receipt=visit["held"+str(j)]["turn"]
        q=loc/("case%02d.json"%j)
        if not q.exists():
            save(q,dict(setting=sig(request),**test(actor,atlas,r,p/"held",receipt,setup,j)))
        data=read(q)
        assert data["setting"]==sig(request) and data["j"]==j and data["receipt"]==receipt
        proof[q.name]=digest(q)
        if (j+1)%6==0:
            print(arm,i,lesson,j+1,flush=True)
    save(loc/"result.json",dict(setting=sig(request),proof=proof))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("lesson",choices=ARMS)
    a=cli.parse_args()
    run(a.root,a.arm,a.seed,a.lesson)
