"""A full simulated writer visit. Render, act, score, then ask the direct control."""
from hashlib import sha256
import json
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from quarto_cases import (subjects,ask,layout,quality,correct,LIMIT,TICKS,ALL,OPEN,ENDS,
                          BRANCH,COURSES)
from quarto_train import audit,restore,source,LOCK,FAMILIES,KINDS
from doorway_run import launch,rating,source_eval,CAP,Menu
from ribbon_screen import write,save_turn
from daybook_run import direct
from ribbon_port import initialize
from book_train import signature,store,digest,atomic
from galley_run import replay

VIEWS=("natural","mirror")


def setup(root,family,i,course,kind,proof):
    code={**source(),**source_eval(),"quarto_run":digest(Path(__file__))}
    return dict(family=family,seed=i,course=course,readout=proof,kind=kind,
        audit=audit(root,i),cases=LOCK,pieces=LIMIT,ticks=TICKS,menu=CAP,code=code,
        engine=str(torch.__version__))


def folder(root,family,i,course,kind):
    return root/("v2quarto"+kind+course+family+str(i))


def save(f,v):
    if f.exists():
        assert json.loads(f.read_bytes())==v
    else:
        store(f,v)


def index(d,k):
    return "case"+str(d["i"])+"_"+k


def in_menu(actor,bank,d,k,view,prior=None,cursor=None):
    q=ask(d,k)
    desk=Menu(bank,layout(d,k),q["prompt"],view,cursor)
    entry,moves,dec=launch(actor,prior,desk,q["prompt"],True)
    rec=dict(stage=k,**dec,**rating(q,view,dec))
    return desk,entry,moves,rec


def opening(folder,cfg,actor,bank):
    f=folder/"openings.json"
    if f.is_file():
        t=json.loads(f.read_bytes())
        assert t["setup"]==signature(cfg) and t["file"]==digest(folder/"openings.npy")
        return
    rows=[]
    waves=[]
    for d in subjects():
        for k in OPEN:
            for view in VIEWS:
                _,_,moves,rec=in_menu(actor,bank,d,k,view)
                waves.append(moves)
                rows.append(dict(i=d["i"],view=view,**rec))
    file=folder/"openings.npy"
    arr=np.concatenate(waves)
    if file.is_file():
        assert np.array_equal(np.load(file,allow_pickle=False),arr)
    else:
        def put(p):
            with p.open("xb") as fp:
                np.save(fp,arr,allow_pickle=False)
        atomic(file,put)
    save(f,dict(setup=signature(cfg),rows=rows,file=digest(file)))
    print(cfg["kind"],cfg["family"],cfg["seed"],cfg["course"],"opened",
          sum(x["success"] for x in rows),"of",len(rows),flush=True)


def trial(folder,cfg,actor,bank,d,k,prior=None):
    before=time.monotonic()
    label=index(d,k)
    world,entry,moves,r=in_menu(actor,bank,d,k,"natural",*(prior or (None,None)))
    future=None
    if entry is None:
        t=dict(clean=0,submitted=0,used=0,draws=0,held=int(world.down),retries=0)
    else:
        after,tape,t=write(actor,entry,world,TICKS,label,LIMIT-1)
        # Entering an application has already drawn the first piece.
        t["draws"]+=1
        assert t["draws"]<=LIMIT
        t["clean"]=int(t["clean"] and world.send==world.text and not world.double
                     and after.memory.retries==world.dropped and after.opening)
        if t["clean"]:
            future=after,(world.x,world.y)
        moves=np.concatenate((moves,tape))
    t.update(double=world.double,seconds=time.monotonic()-before,study=signature(cfg),
             decision=r,stage=k,group=d["i"],x=float(world.x),y=float(world.y))
    save_turn(folder,label,t,moves,world.text)
    info=dict(**r,receipt=digest(folder/(label+".json")),clean=t["clean"],
          submitted=t["submitted"],used=t["used"],ink=len(world.text),pressing=t["held"],
          text=t["text"],trace=t["trace"],draws=t["draws"],retries=t["retries"],
          dropped=world.dropped,written=int(bool(world.typed)),
          typed_wrong=int(bool(world.typed and world.opened!=ask(d,k)["intent"])))
    return (info,world.text),future


def physical(dest,cfg,actor,bank,d):
    results={}
    # Control turns are independent, not practice the writer can see.
    for k in OPEN[1:]:
        results[k],_=trial(dest,cfg,actor,bank,d,k)
    results["draft"],state=trial(dest,cfg,actor,bank,d,"draft")
    if state is not None:
        results["item"],state=trial(dest,cfg,actor,bank,d,"item",state)
    if state is not None:
        for route in BRANCH:
            variant=replay(state)
            for phase in ENDS:
                k=route+"_"+phase
                results[k],variant=trial(dest,cfg,actor,bank,d,k,variant)
                if variant is None:
                    break
    return results


def bypass(pair,d,i):
    # Never observed by the actor. Always computed after the physical history.
    res={}
    def step(k,state=None):
        x=(None,initialize(i)) if state is None else state
        new,text,t=direct(pair,x,ask(d,k)["prompt"],LIMIT)
        res[k]=text,t
        return new if t["clean"] else None
    for k in ("wait","gave"):
        step(k)
    prefix=step("draft")
    if prefix is not None:
        prefix=step("item",prefix)
    if prefix is not None:
        for route in BRANCH:
            variant=replay(prefix)
            for phase in ENDS:
                variant=step(route+"_"+phase,variant)
                if variant is None:
                    break
    return res


def assemble(d,sent,free):
    rows=[]
    for k in ALL:
        t,msg=sent.get(k,({},""))
        raw,base=free.get(k,("",{}))
        directok=int(bool(base) and correct(d,k,raw,base["submitted"]))
        match=int(bool(base and t.get("clean") and base["clean"] and raw==msg
                   and t["draws"]==base["draws"]))
        if k=="quiet":
            good=complete=int(bool(t["success"] and not t["written"]))
        else:
            good=int(bool(t) and correct(d,k,msg,t["submitted"]))
            complete=int(bool(good and match and t["success"] and not t["typed_wrong"]))
        info=dict(t)
        info.update(stage=k,attempted=int(bool(t)),comparison=int(bool(base)),delivered=match,
                     direct=directok,answer=good,complete=complete,control=base)
        rows.append(info)
    return rows


def visit(dest,cfg,actor,bank,pair,d):
    label="case"+str(d["i"])
    f=dest/(label+".json")
    out=dest/(label+".private")
    if f.is_file():
        doc=json.loads(f.read_bytes())
        assert doc["setup"]==signature(cfg) and doc["control"]==digest(out)
        return
    sent=physical(dest,cfg,actor,bank,d)
    free=bypass(pair,d,cfg["seed"])
    content=json.dumps({k:v for k,(v,_) in free.items()},sort_keys=True,ensure_ascii=True).encode()
    if out.exists():
        assert out.read_bytes()==content
    else:
        atomic(out,lambda p:p.write_bytes(content))
    rows=assemble(d,sent,free)
    story=quality(d,sent["draft"][1],sent["draft"][0]["submitted"])
    control=quality(d,free["draft"][0],free["draft"][1]["submitted"])
    save(f,dict(setup=signature(cfg),i=d["i"],control=digest(out),
                physical=story,direct=control,rows=rows))
    print(cfg["family"],cfg["seed"],cfg["course"],label,
          [x["complete"] for x in rows],story,flush=True)


@torch.inference_mode()
def run(root,family,i,course,kind,part):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    pair,actor,bank,proof=restore(root,family,i,course,kind)
    cfg=setup(root,family,i,course,kind,proof)
    dest=folder(root,family,i,course,kind)
    dest.mkdir(exist_ok=True)
    save(dest/"settings.json",cfg)
    if part=="open":
        opening(dest,cfg,actor,bank)
        return
    assert kind=="live"
    for d in subjects():
        if part=="all" or int(part)==d["i"]:
            visit(dest,cfg,actor,bank,pair,d)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("course",choices=COURSES)
    cli.add_argument("kind",choices=KINDS)
    cli.add_argument("part",choices=("open","all","0","1","2","3"))
    args=cli.parse_args()
    run(args.root,args.family,args.seed,args.course,args.kind,args.part)
