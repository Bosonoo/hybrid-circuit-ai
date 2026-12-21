"""Two openings from identical light, actual simulated action only."""
import argparse
import copy
from pathlib import Path
import sys
import time
from types import MethodType
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from twins_cases import exam,ARMS,sig,streams,appended,SIZE,RESERVE
from surpriser_run import (identity,digest,MODELS,save,read,folder as parent,models,
                            TEMPERATURE,THRESHOLD,proof,free)
from coda_run import (segment,checkpoint,restore_state,fingerprint,record,prefix,
                      first,replay,MOTION,QUIET,EDITOR,LIMIT)
from afterimage_cell import Retina
from daybook_cell import DeskWriter

LOCK="1ea9effd0f4888a9fc6e96e639a2b90d27191d71b0f5ce79ebf9c44281cabbb8"


def config(h,a,i):
    p=parent(h,a,i)/"proposals"
    assert read(p/"settings.json")==identity(h,a,i)
    assert read(p/"restart.json")["proof"]==digest(p/"result.json")
    return dict(seed=i,arm=a,exam=LOCK,earlier=digest(p/"result.json"),
            replayed=digest(p/"restart.json"),temperature=TEMPERATURE,
            gate=THRESHOLD,moves=MOTION,quiet=QUIET,cap=EDITOR,contacts=LIMIT,
            engine=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py"))
             for k in ("twins_cases","twins_run","surpriser_run","surprise_run","notepad_run",
                       "notepad_desk","daybook_cell","bookplate_run","bookplate_world",
                       "coda_run","ribbon_screen","afterimage_cell")})


def folder(h,a,i):
    return h/("v2twins"+a+str(i))


def sampled(writer):
    # Same probabilities as the earlier screen test. The physical actor
    # draws only when a previous piece has visibly arrived.
    desk=copy.copy(writer.desk)
    desk.propose=MethodType(DeskWriter.propose,desk)
    return Retina(desk,True)


def field(steps,w,atlas,r,key,part,carry,doc,message=None):
    if not carry:
        return None,doc
    card=dict(r)
    if message is not None:
        card[part]=message
    before=fingerprint(carry[0])
    after,stored=segment(steps,w,atlas,card,key,part,replay(carry),doc)
    entry,motion,typed=steps[key]
    assert entry["before"]==before and fingerprint(carry[0])==before
    # Parent simulator returns only the current submitted response.
    sent=entry["submitted"]
    destination=entry["opened"]
    assert stored==(typed if destination==0 and sent else doc)
    document=appended(doc,destination,sent,typed)
    entry["page_before"]=sig(doc)
    entry["page_after"]=sig(document)
    return after,document


def opening(dest,writer,atlas,r,setup,source,i,j,b):
    stem="start%02d_%d"%(j,b)
    path=dest/(stem+".json")
    state=dest/(stem+".pt")
    seed=streams(i,SIZE+j)[b]
    previous=source/("case%02d.json"%(SIZE+j))
    earlier=read(previous)
    ref=earlier["visits"]["open"]
    records=previous.with_suffix(".private")
    assert earlier["outputs"]==digest(records)
    if not path.exists():
        t=time.monotonic()
        tests={}
        rng=torch.Generator().manual_seed(seed).get_state()
        pending=writer.desk.birth()._replace(rng=rng)
        end,page=field(tests,writer,atlas,r,"start","write",(pending,None),"")
        entry,commands,typed=tests["start"]
        assert entry["visible"]==ref["image"] and entry["first"]==ref["initial"]
        assert entry["initial"]==ref["menu"] and entry["owner"]==ref["observed"]
        # A mismatch in execution is scored. The expected text is accessible
        # only here in the examiner, after the actor has finished.
        reported=read(records).get("open_sample"+str(b))
        consistent=int(reported is not None and entry["opened"]==0 and
                       entry["submitted"] and typed==reported and
                       ref["sample"+str(b)]["ended"])
        log=record(dest,stem,tests)
        receipt=checkpoint(state,end) if end else ""
        save(path,dict(settings=setup,j=j,b=b,seed=seed,clock=proof(rng),
            source=digest(previous),document=sig(page),proposal=consistent,
            cut=receipt,seconds=time.monotonic()-t,**log))
    data=read(path)
    assert data["source"]==digest(previous) and data["settings"]==setup
    assert data["answers"]==digest(path.with_suffix(".private"))
    assert data["actions"]==digest(path.with_suffix(".npz"))
    entry=data["entries"]["start"]
    typed=read(path.with_suffix(".private"))["start"]
    doc=appended("",entry["opened"],entry["submitted"],typed)
    assert sig(doc)==data["document"] and bool(data["cut"])==bool(entry["complete"])
    if not data["cut"]:
        return None,doc,digest(path)
    assert digest(state)==data["cut"]
    live=restore_state(state)
    assert entry["review"]==fingerprint(live[0])
    return live,doc,digest(path)


def aside(steps,w,atlas,r,live,doc):
    later,paper=field(steps,w,atlas,r,"aside","edit",live,doc,r["aside"])
    field(steps,w,atlas,r,"own","check",later,paper)
    return later,paper


def forecast(w,atlas,r,old,doc):
    # What would the spelling have been on an examiner copy before the
    # first click? It never advances or selects actions for the writer.
    if old is None:
        return {}
    state=first(w,atlas,r,replay(old),doc,"check")
    if state.first<0:
        return {}
    thought=state.page.language
    text,stop,used,initial=free(w,replay(thought),state.page.rng.clone())
    return dict(route=state.first,history=fingerprint(state.page),word=sig(text),
                stopped=int(stop),pieces=used,score=initial)


def visit(dest,w,atlas,r,setup,j,b,starts,verify=False):
    live,doc,receipt=starts[b]
    _,other,opposite=starts[1-b]
    stem="episode%02d_%d"%(j,b)
    out=dest/(stem+".json")
    if not verify and not out.exists():
        t=time.monotonic()
        steps={}
        field(steps,w,atlas,r,"cancel","quiet",live,doc)
        field(steps,w,atlas,r,"chat","read",live,doc)
        field(steps,w,atlas,r,"direct","check",live,doc)
        corrected,paper=field(steps,w,atlas,r,"change","edit",live,doc,r["change"])
        field(steps,w,atlas,r,"corrected","check",corrected,paper)
        later,remaining=aside(steps,w,atlas,r,live,doc)
        field(steps,w,atlas,r,"exchange","check",later,other)
        field(steps,w,atlas,r,"blank","check",later,"")
        snapshots={}
        for name,state,page in (("direct",live,doc),("own",later,remaining),("corrected",corrected,paper)):
            f=forecast(w,atlas,r,state,page)
            if f:
                assert f["route"]==steps[name][0]["first"]
            snapshots[name]=f
        if steps:
            log=record(dest,stem,steps)
        else:
            log=dict(actions="",answers="",entries={})
        save(out,dict(settings=setup,j=j,b=b,start=receipt,twin=opposite,
             seconds=time.monotonic()-t,spelling=snapshots,common=prefix(steps),**log))
    data=read(out)
    assert data["settings"]==setup and (data["start"],data["twin"])==(receipt,opposite)
    if live is not None:
        assert digest(out.with_suffix(".private"))==data["answers"]
        assert digest(out.with_suffix(".npz"))==data["actions"]
        if verify:
            copied={}
            aside(copied,w,atlas,r,live,doc)
            private=read(out.with_suffix(".private"))
            assert set(copied)==set(data["entries"])&{"aside","own"}
            with np.load(out.with_suffix(".npz"),allow_pickle=False) as actions:
                for name,(meta,moves,typed) in copied.items():
                    assert private[name]==typed and data["entries"][name]==meta
                    assert np.array_equal(actions[name],moves)
    else:
        assert not data["entries"]
    return digest(out),int(live is not None)


@torch.no_grad()
def run(h,a,i,mode,verify=False):
    rows,stamp=exam(h)
    assert sig(stamp)==LOCK and mode in ARMS
    earlier=parent(h,a,i)/"proposals"/mode
    dest=folder(h,a,i)/mode
    cfg=dict(config(h,a,i),variant=mode)
    dest.mkdir(exist_ok=True,parents=True)
    save(dest/"settings.json",cfg)
    key=sig(cfg)
    group,atlas,_=models(h,a,i)
    w=sampled(group[mode])
    checks=0
    receipts=[]
    for j,r in enumerate(rows):
        if verify:
            assert all((dest/("start%02d_%d.json"%(j,k))).exists() for k in (0,1))
        opened=[opening(dest,w,atlas,r,key,earlier,i,j,b) for b in (0,1)]
        for b in (0,1):
            receipt,done=visit(dest,w,atlas,r,key,j,b,opened,verify)
            receipts.append(receipt)
            checks+=done
        if j%2:
            print(a,i,mode,"restart" if verify else "visits",len(receipts),checks,flush=True)
    meta=dict(settings=key,available=checks,episodes=receipts)
    if verify:
        assert read(dest/"result.json")==meta
        save(dest/"restart.json",dict(verification=digest(dest/"result.json"),available=checks,
                                      episodes=2*RESERVE))
    else:
        save(dest/"result.json",meta)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("mode",choices=ARMS)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    run(args.root,args.arm,args.seed,args.mode,args.verify)
