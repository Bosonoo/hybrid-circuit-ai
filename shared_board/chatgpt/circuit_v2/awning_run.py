"""Repeat the old opening, then score the changed sensor on exactly the same pages."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stationery_run import (line,codes,fingerprint,replay,equal,save_turn,branch,FORK,snap,
       restore,replace,settings as prior,sampler,Outlet,load,store,setup,FIRST,FAMILIES)
from bookplate_run import read_page,sheet,MOTION,digest,signature
from awning_cell import RoundTrip,METHODS
from awning_world import lock,cases,setup as room,CONDITIONS

LOCK="1785280c4d50fc4c5979b092ef613ea834c48cd7e36db5e254efd1248a49005b"


def settings(family,i,cfg):
    return dict(seed=i,family=family,source=signature(cfg),test=LOCK,motion=MOTION,
           code={s:digest(Path(__file__).with_name(s+".py")) for s in
                   ("awning_cell","awning_world","awning_run","bookplate_cell","stationery_run","canopy_cell")})


def equate(a,b):
    equal((a[0],a[1].state),(b[0],b[1].state))
    assert np.array_equal(a[2],b[2]) and a[3:]==b[3:]
    x,y=a[1].surface,b[1].surface
    if x is None or y is None:
        assert x is y
    else:
        assert all(np.array_equal(u,v) for u,v in zip(x,y,strict=True))


def reach(actor,world):
    state=actor.ready()
    first=world.frame()
    hidden=replay(world)
    hidden.content="A distinct private draft"
    hidden.wish="different"
    hidden.case.update(phrase="other",grade=11)
    hidden.changed=True
    assert np.array_equal(first,hidden.frame())
    equate(actor.move(first,state),actor.move(hidden.frame(),replay(state)))
    stamp=sha256(first.tobytes()).hexdigest()
    before=fingerprint(state.state.page)
    q=line(actor.w,first,68)
    observed=int(q is not None and np.array_equal(q,codes(world.message)))
    doc=0
    tape=[]
    observations=[]
    held=0
    timing=[]
    comparison=None
    picture=""
    extra=0.
    for i in range(2*MOTION):
        if i>=MOTION and not world.viewing:
            break
        if world.viewing and i>=timing[0]+MOTION:
            break
        frame=world.frame()
        if not state.state.viewed and world.viewing:
            picture=sha256(frame.tobytes()).hexdigest()
            actual=read_page(actor.w,frame)
            doc=int(actual is not None and np.array_equal(actual,codes(sheet(world.content))))
        if i==4:
            comparison=replay((world,state))
        answer=actor.move(frame,state)
        if comparison is not None and i<14:
            other,s=comparison
            twin=actor.move(other.frame(),s)
            equate(answer,twin)
            other.step(twin[0])
            comparison=(other,twin[1])
            held+=1
        action,state,raw,why,n=answer
        observations.append((why,int(n),int(state.state.viewed),float(raw[2])))
        tape.append(action)
        world.step(action)
        if world.edge==1:
            timing.append(i+1)
        if state.state.closed and not world.down:
            break
    entry=actor.join(world.frame(),state)
    state=state.state
    if state.viewed:
        extra=float(state.page.language[-1][1].abs().sum())
    assert len(timing)==world.attempts==len(world.choices)
    path=np.asarray(tape,dtype=np.float32)
    data=dict(start=stamp,history=before,file=picture,seen=observed,doc=doc,restored=held,hidden=1,
              first=state.first,initial=state.light.tolist(),second=state.choice,
              levels=state.levels.tolist(),closed=state.closed,read=int(state.viewed),current=extra,
              selected=world.selected,opened=world.opened,choices=world.choices,contact=timing,
              accesses=world.visits,presses=world.attempts,missed=world.missed,entered=int(entry is not None),
              move=len(path),pressure=int((path[:,2]>=.65).sum()),held=int(world.down),
              moving=int((np.linalg.norm(path[:,:2],axis=1)>.1).sum()))
    return entry,path,data,observations


def label(j,layout,mode):
    if layout=="same" and mode=="last":
        return "r"+str(j)
    return layout+mode+str(j)


def panel(actor,bank,outlet,where,head,d,k,mode,control):
    j=d["index"]
    tag=label(j,k,mode)
    receipt=where/(tag+".json")
    if receipt.exists():
        assert load(receipt)["head"]==head
        return digest(receipt)
    start=time.monotonic()
    w=room(bank,d,k)
    ready,path,way,trace=reach(RoundTrip(actor,mode),w)
    assert len(path)==w.time==len(trace)
    xy=(w.x,w.y)
    mark=fingerprint(ready) if ready is not None else ""
    pieces={}
    if k=="same" and mode=="now":
        old=load(control/("r"+str(j)+".json"))
        assert old["way"]==way and old["entry"]==mark
        assert sha256(path.tobytes()).hexdigest()==old["trace"]
    if k=="same" and mode=="last" and ready is not None:
        assert not w.down
        for key in FORK:
            pieces[key]=branch(actor,bank,outlet,ready,xy,d,key,where,head)
            assert fingerprint(ready)==mark
    doc=dict(head=head,index=j,way=way,xy=list(xy),entry=mark,parts=pieces,
       preserved=snap(ready) if ready is not None else "",seconds=time.monotonic()-start,
       layout=k,mode=mode,light=trace)
    save_turn(where,tag,doc,path,"")
    return digest(receipt)


@torch.inference_mode()
def run(root,family,i):
    setup("cpu",FIRST+i)
    assert lock()==LOCK
    actor,bank,proof=replace(restore,root,family,i,"after","stationery")
    weights,hand=sampler(root,i)
    outlet=Outlet(weights,i)
    base=prior(family,i,proof,hand)
    tag=family+str(i)
    control=root/("v2stationeryafter"+tag)
    assert load(control/"settings.json")==base
    old=load(control/"complete.json")
    assert old["head"]==signature(base) and len(old["parts"])==48
    cfg=settings(family,i,base)
    where=root/("v2awning"+tag)
    where.mkdir(exist_ok=True)
    path=where/"settings.json"
    if not path.exists():
        store(path,cfg)
    assert load(path)==cfg
    head=signature(cfg)
    names={}
    for d in cases():
        j=d["index"]
        assert digest(control/("r"+str(j)+".json"))==old["parts"][str(j)]
        for k in CONDITIONS:
            for mode in METHODS:
                proof=panel(actor,bank,outlet,where,head,d,k,mode,control)
                names[label(j,k,mode)]=proof
        if (j+1)%6==0:
            print(family,i,j+1,len(names),flush=True)
    done=where/"complete.json"
    assert len(names)==288
    if not done.exists():
        store(done,dict(head=head,parts=names))
    assert load(done)==dict(head=head,parts=names)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    args=p.parse_args()
    run(args.root,args.family,args.seed)
