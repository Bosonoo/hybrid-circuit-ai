"""PARCHMENTDESK. Simulated writing, consulting and resumption. No OS device."""
from pathlib import Path
import argparse
import time
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parchment_run import (state,PHASES,MODELS,folder,attach,restore,actors,sheets,LOCK,digest,
                           read,save,sig,THRESHOLD)
from parchment_cases import stream,OBJECTS
from parchment_paths import first,substitute
from earmarkr_desk import (sample,sampled,field,record,compare,checkpoint,restore_state,fingerprint,
                          QUIET,MOTION,EDITOR,LIMIT,proof,bits,forecast,prefix)
from twins_cases import appended,number

COMPETITORS=("base","signal")
VIEWS=("own","exchange","blank")
N=32


def settings(h,a,i):
    p=folder(h,a,i)/"exam"
    cfg=state(h,a,i)
    assert read(p/"settings.json")==cfg
    assert read(p/"restart.json")["results"]==digest(p/"result.json")
    link=digest(p/"fresh"/"choices.json")
    assert read(p/"result.json")["fresh"]==link
    return dict(arm=a,seed=i,origin=sig(cfg),choices=link,course=LOCK,
            n=N,motion=MOTION,quiet=QUIET,editor=EDITOR,limit=LIMIT,threshold=THRESHOLD,
            phase=list(PHASES),versions=list(COMPETITORS),views=list(VIEWS),
            engine=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py")) for k in
            ("parchment_desk","parchment_run","parchment_cell","parchment_paths","parchment_cases",
             "earmarkr_desk","earmark_desk","earmark_cell","twins_run","twins_cases","coda_run",
             "lookback_run","notepad_run","notepad_desk","surprise_run","surpriser_cell",
             "daybook_cell","bookplate_world","afterimage_cell","ribbon_screen")})


def opening(q,x,w,atlas,r,key,i,j,restart):
    stem="start%02d"%j
    path=q/(stem+".json")
    snap=path.with_suffix(".pt")
    sd=stream("fresh",i,j)
    assert x["source"]==sig(r) and x["draw"]==sd
    if not restart and not path.exists():
        begin=time.monotonic()
        moves,after,doc,rng=sample(sd,w,atlas,r)
        entry,_,typed=moves["start"]
        assert entry["visible"]==x["image"] and entry["owner"]==x["observed"]
        assert entry["first"]==x["route0"] and entry["initial"]==x["menu0"]
        same=int(bool(x["ended"] and entry["opened"]==0 and entry["submitted"] and
                      sig(typed)==x["answer"]))
        if after and same:
            assert bits(after[0].language)==x["live"] and proof(after[0].rng)==x["position"]
        bundle=record(q,stem,moves)
        cut=checkpoint(snap,after) if after else ""
        save(path,dict(setup=key,j=j,seed=sd,clock=rng,source=sig(x),document=sig(doc),
             same=same,cut=cut,seconds=time.monotonic()-begin,**bundle))
    z=read(path)
    assert (z["setup"],z["j"],z["source"],z["seed"])==(key,j,sig(x),sd)
    assert digest(path.with_suffix(".private"))==z["answers"]
    assert digest(path.with_suffix(".npz"))==z["actions"]
    typed=read(path.with_suffix(".private"))["start"]
    entry=z["entries"]["start"]
    doc=appended("",entry["opened"],entry["submitted"],typed)
    assert sig(doc)==z["document"] and bool(z["cut"])==bool(entry["complete"])
    live=None
    if z["cut"]:
        assert digest(snap)==z["cut"]
        live=restore_state(snap)
        assert fingerprint(live[0])==entry["review"]
    return live,doc,digest(path)


def diminished(live,prior):
    if not live:
        return None
    page,cursor=live
    first=page.language
    weak=substitute(first,prior)
    assert bits(substitute(weak,first[-1][-1]))==bits(first)
    return page._replace(language=weak),cursor


def fork(w,atlas,r,saved,doc,prior):
    """Only the scoring environment sees text. Proposals get actual simulated feedback."""
    turns={}
    if saved is None:
        return turns,{},{}
    field(turns,w,atlas,r,"chat","read",saved,doc)
    field(turns,w,atlas,r,"cancel","quiet",saved,doc)
    states={"intact":(saved,doc),"neutral":(diminished(saved,prior),doc)}
    for name in ("aside","change"):
        states[name]=field(turns,w,atlas,r,name,"edit",saved,doc,r[name])
    assert tuple(states)==PHASES
    logs={}
    predictions={}
    item=number(r,doc)
    for phase,(live,paper) in states.items():
        if not live:
            continue
        # Replace the object on a paired examiner world only when the real pen wrote a valid line.
        peer=paper
        if item>=0 and paper==doc:
            peer=r["hero"]+" found the "+OBJECTS[(item+1)%len(OBJECTS)]+"."
        entries={}
        for view,content in zip(VIEWS,(paper,peer,""),strict=True):
            field(entries,w,atlas,r,view,"check",live,content)
        logs[phase]=prefix(entries)
        # A copy sees only the initial menu to forecast a forced direct reply.
        # The real simulated trajectories above have already ended.
        pred=forecast(w,atlas,r,live,paper)
        if pred:
            assert pred["route"]==entries["own"][0]["first"]
            predictions[phase]=pred
        turns.update({phase+"_"+k:v for k,v in entries.items()})
    return turns,logs,predictions


def visit(q,writer,atlas,r,key,j,origin,prior,mode,restart):
    stem=mode+"%02d"%j
    path=q/(stem+".json")
    live,doc,start=origin
    if not restart and not path.exists():
        t=time.monotonic()
        moves,logs,pred=fork(writer,atlas,r,live,doc,prior)
        bundle=record(q,stem,moves) if moves else dict(actions="",answers="",entries={})
        save(path,dict(setup=key,j=j,mode=mode,source=sig(r),start=start,common=logs,spelling=pred,
                       seconds=time.monotonic()-t,**bundle))
    z=read(path)
    assert (z["setup"],z["j"],z["mode"],z["source"],z["start"])==(key,j,mode,sig(r),start)
    assert bool(z["entries"])==bool(live)
    if live:
        assert z["answers"]==digest(path.with_suffix(".private"))
        assert z["actions"]==digest(path.with_suffix(".npz"))
    if restart:
        steps,logs,pred=fork(writer,atlas,r,live,doc,prior)
        assert logs==z["common"] and pred==z["spelling"]
        assert set(steps)==set(z["entries"])
        if steps:
            assert compare(q,stem,steps,{k:k for k in steps})==len(steps)
    return digest(path),len(z["entries"])


@torch.no_grad()
def run(h,a,i,restart=False):
    p=folder(h,a,i)
    cfg=settings(h,a,i)
    q=p/"desk"
    if not restart:
        q.mkdir(exist_ok=True)
        save(q/"settings.json",cfg)
    assert read(q/"settings.json")==cfg
    key=sig(cfg)
    actors0,bank,_=actors(h,a,i)
    old=actors0["linked"]
    decision=restore(p,"signal",read(p/"settings.json"))
    writers=dict(base=sampled(old),signal=sampled(attach(old,decision)))
    assert tuple(writers)==COMPETITORS
    _,decks,seal=sheets(h)
    panel=decks["fresh"]
    ref=p/"exam"/"fresh"
    control=read(ref/"choices.json")["receipts"]
    assert seal==LOCK and len(panel)==len(control)==N
    receipts=[]
    total=0
    for j,r in enumerate(panel):
        path=ref/("case%02d.json"%j)
        assert digest(path)==control[j]
        item=read(path)["tree"]
        x=item["start"]
        origin=opening(q,x,writers["signal"],bank,r,key,i,j,restart)
        t,obs=first(old,bank,r,r["write"])
        assert obs["identical"] and obs["image"]==x["image"] and t.first==x["route0"]
        prior=t.page.language[-1][-1]
        if origin[0] and read(q/("start%02d.json"%j))["same"]:
            assert bits(diminished(origin[0],prior)[0].language)==item["choices"][1]["query"]
        result=dict(j=j,start=origin[2])
        for mode,w in writers.items():
            check,n=visit(q,w,bank,r,key,j,origin,prior,mode,restart)
            result[mode]=check
            total+=n
        receipts.append(result)
        if j%4==3 or j==0:
            print(a,i,"checked" if restart else "physical",j+1,total,flush=True)
    summary=dict(setup=key,receipts=receipts,segments=total)
    if not restart:
        save(q/"result.json",summary)
    assert read(q/"result.json")==summary
    if restart:
        save(q/"restart.json",dict(result=digest(q/"result.json"),verified=total))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=MODELS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
