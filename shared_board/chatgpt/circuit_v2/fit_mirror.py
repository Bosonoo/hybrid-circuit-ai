"""Fit a key-effect contact to isolated optical pairs. No words or visits."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from join_union import neutral
from mirror import Mirror,optical,caret
import paper_window as w
from trainer import now
from visit_full import write,fp


TRAIN=17512003
HELD=17522009
BITS=("mirror.py","mirror_edge.py","fit_mirror.py","quiet_ink.py","recital.py","keyworld.py",
      "page.py","page_fit.py","contract.py","paper_window.py","local_order.py")
N=256
STEPS=400
RATE=.03


def digest(z):
    return hashlib.sha256(z.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def examples(net,pad,stream,n,held=False):
    assert n%4==0
    rand=lambda a:torch.randint(a,(n,),generator=stream)
    uniform=lambda:torch.rand(n,1,generator=stream)
    status=torch.arange(n)%4
    name=1+rand(64)
    style=rand(2)
    wrong=1+((name-1)+1+rand(63))%64
    assert (wrong!=name).all()
    # Echoed as pressed, echoed as a different printable, swallowed,
    # or one stale display. The current and next cells are visible.
    displayed=torch.where(status==1,wrong,name)
    ink=pad.glyphs[style,displayed].flatten(1)
    mark=caret("cpu").flatten()[None]
    present=(status<2)[:,None]
    a=torch.where(present,ink,mark)
    b=torch.where(present,mark,torch.zeros_like(ink))
    gain=(.065+.12*uniform()) if held else (.4+.48*uniform())
    offset=(1.-gain)*uniform()
    reverse=rand(2).bool()[:,None]
    def render(cell):
        y=cell*gain+offset
        return torch.where(reverse,1.-y,y)
    physical=torch.tensor([ord(t)-32 for t in pad.charset[1:]])[name-1]
    key,shift=pad.teacher[physical].unbind(1)
    levels=torch.zeros(n,io.LINES)
    levels[torch.arange(n),key]=1.
    levels[:,io.K]=shift.float()
    letter=net.key_read(levels)
    assert torch.equal(letter.argmax(1),name)
    z=optical(net,render(a),render(b),gain,letter,(status!=3)[:,None])
    # A key label belongs only to this calibration. Index zero is idle.
    erase=1+io.KEYS.index("Backspace")
    goal=torch.where(status==1,erase,0)
    tag=torch.stack((style,name,displayed,status,key,shift),1)
    return z,status,goal,digest(torch.cat((tag.float(),gain,offset,reverse.float(),z),1))


def snap(net,opt,stream):
    return dict(contact=net.confirmation.state_dict(),adam=opt.state_dict(),
                stream=stream.get_state(),rng=ck.rng("cpu"))


def proof(d):
    h=hashlib.sha256()
    def add(x):
        if torch.is_tensor(x):
            h.update(digest(x).encode())
        elif isinstance(x,dict):
            for k in sorted(x):
                add(k)
                add(x[k])
        elif isinstance(x,(list,tuple)):
            for z in x:
                add(z)
        else:
            h.update(repr(x).encode())
        h.update(b"|")
    add(d)
    return h.hexdigest()


def learn(net,pad,stream,opt,step):
    z,status,goal,batch=examples(net,pad,stream,N)
    opt.zero_grad(set_to_none=True)
    out,matrix=net.confirmation(z)
    action=matrix.index_select(0,status)
    loss=F.cross_entropy(out,status)+F.cross_entropy(action,goal)
    if not torch.isfinite(loss):
        raise FloatingPointError("bad objective")
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.confirmation.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    row=dict(step=step,batch=batch,loss=float(loss.detach()),grad=float(grad),
         answer=int((out.argmax(1)==status).sum()),finger=int((action.argmax(1)==goal).sum()))
    if 200<=step<=210:
        row["trace"]=proof(snap(net,opt,stream))
    return row


@torch.no_grad()
def evaluate(net,pad,seed):
    stream=torch.Generator().manual_seed(HELD+seed)
    z,status,goal,batch=examples(net,pad,stream,4096,True)
    out,hand=net.confirmation(z)
    category=out.argmax(1)
    finger=hand.index_select(0,category).softmax(-1)
    exact=finger.argmax(1)==goal
    rows=[]
    for rank,kind in enumerate(("right","substitution","missing","stale")):
        mask=status==rank
        n=int(mask.sum())
        right=int((mask&(category==status)&exact).sum())
        forbidden=int((mask&(goal==0)&(finger[:,1:].amax(1)>=.65)).sum())
        rows.append(dict(condition=kind,n=n,right=right,forbidden=forbidden,
                confidence=float(finger[mask].amax(1).min()),passed=right>=.99*n and
                not forbidden and (rank!=1 or float(finger[mask,1:].amax(1).min())>=.65)))
    return dict(batch=batch,conditions=rows,passed=all(v["passed"] for v in rows))


def load(a):
    parent=parent_check(a.checkpoint,"phrase.json")
    original,d=assembly.load(a.checkpoint,"cpu")
    assert d["config"]["stage"]=="rehearse_phrase"
    seed=original.core.seed
    seed_value=TRAIN+seed
    torch.manual_seed(seed_value)
    np.random.seed(seed_value)
    random.seed(seed_value)
    net=Mirror(seed)
    missing,extra=net.load_state_dict(d["model"],strict=False)
    assert not extra and set(missing)=={"confirmation.event.weight","confirmation.event.bias",
                                         "confirmation.act.weight"}
    net.core.refresh()
    net.eval().requires_grad_(False)
    net.confirmation.requires_grad_(True)
    with torch.no_grad():
        s=net.initial(2)
        t=original.initial(2)
        assert ck.differences(s[:-1],t)==0.
        x=neutral(s)
        y,after,pkt=net.tick(x,s)
        assert ck.differences((y,after[:-1],pkt),original.tick(x,t))==0.
    cfg=io.Config(seed=seed,batch=N,ticks=1,lr=RATE,stage="rehearse_mirror",horizon=STEPS,device="cpu")
    meta=dict(seed=seed,checkpoint_parent=a.checkpoint,source=parent["sha256"],stage=cfg.stage,
         origin=seed_value,held=HELD+seed,device="cpu",batch=N,rate=RATE,horizon=STEPS,
         os_input=False,usd=0,engine="Adam",continuity="isolated pairs",stamp=cfg.stamp())
    return net,d,meta,cfg


def run(a):
    net,base,meta,cfg=load(a)
    pad=w.Pad("cpu")
    source=ck.source()
    stream=torch.Generator().manual_seed(meta["origin"])
    opt=torch.optim.Adam(net.confirmation.parameters(),lr=RATE)
    folder=ck.private(a.name)
    if a.resume:
        parent=ck.locate(a.resume)
        assert parent.stem=="u000200"
        saved=ck.read(a.resume)
        assert saved["stamp"]==cfg.stamp() and saved["about"]==meta and saved["step"]==200
        for name in BITS:
            assert source[name]==saved["sources"][name]
        net.load_state_dict(saved["model"])
        net.core.refresh()
        opt.load_state_dict(saved["adam"])
        stream.set_state(saved["stream"])
        ck.restore(saved["rng"],"cpu")
        expected=ck.read(ck.reference(parent.parent/"u000400.pt"))
        assert proof(snap(net,opt,stream))==expected["history"][199]["trace"]
        rows=[]
        for j in range(201,211):
            record=learn(net,pad,stream,opt,j)
            assert ck.differences(record,expected["history"][j-1])==0.
            rows.append(record)
        folder.mkdir(exist_ok=False)
        ck.record(folder/"replayed.json",dict(**meta,at=now(),resume=a.resume,digest=fp(a.resume),
               first=201,last=210,rows=rows,passed=True,original=fp(ck.reference(parent.parent/"u000400.pt"))))
        print(a.name,"replayed exactly",len(rows),flush=True)
        return
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),config=asdict(cfg),sources=source))
    t=time.perf_counter()
    trace=[]
    for j in range(1,STEPS+1):
        row=learn(net,pad,stream,opt,j)
        trace.append(row)
        if j in (1,100,200,300,400):
            print(a.name,j,row["loss"],row["answer"],row["finger"],flush=True)
        if j in (200,400):
            data=dict(config=asdict(cfg),stamp=cfg.stamp(),release=base["release"],
                sources=source,model=net.state_dict(),adam=opt.state_dict(),rng=ck.rng("cpu"),
                stream=stream.get_state(),step=j,about=meta,history=trace,scheduler="constant")
            name=write(folder,f"u{j:06d}",data)
    elapsed=time.perf_counter()-t
    again,last=assembly.load(name,"cpu")
    assert ck.differences(data,last)==0.
    assert all(torch.equal(v,last["model"][k]) for k,v in base["model"].items())
    dimensions=net.dimensions(net.initial(1))
    update=sum(v.numel() for v in net.confirmation.parameters())
    assert update==4*5+4*(io.K+1)
    held=evaluate(again,pad,cfg.seed)
    ck.record(folder/"mirror.json",dict(**meta,checkpoint=name,sha256=fp(name),steps=STEPS,
              history=trace,settled=held,dimensions=dimensions,trainable=update,updates=STEPS,seconds=elapsed,
              neutral=0.,verified=True))
    print(name,held["passed"],held["conditions"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--resume")
    run(p.parse_args())
