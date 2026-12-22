"""WORDCURRENTR. Align retrieved evidence during training, without changing the reader."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordcurrentr_cases as task
import wordcurrent_cell as first
from wordcurrent_cell import (Reader,act,readings,body,STEPS,BATCH,RATE,TESTS,training_data,
     prior,check_initial,unfold)


def answer(net,bundle,mask):
    x,counts,q,ordinary=bundle
    b,d=counts.shape[:2]
    z,a=net.sense(x)
    z=z.reshape(b,d,-1)
    a=a.reshape(b,d,body.ROWS+1,body.LIMIT)
    s=net.empty(b,5)
    for k in range(d-1):
        s=net.charge(z[:,k],a[:,k],counts[:,k],body.SELF if k in (0,2) else body.OWNER,s)
        if k==1:
            s=prior.after_prefix(s,mask)
    shown=torch.bmm(a[:,-1,body.ROWS:],counts[:,-1]).squeeze(1)
    cue=net.sense(q)[0]
    r=net.decide(cue,unfold(s,5)).reshape(b,5,-1)
    paths=torch.cat((ordinary.unsqueeze(2),shown.unsqueeze(2),s.values.transpose(1,2)),2)
    # Compare evidence about fixed anchors only. Column 1 (the accepted
    # spelling) differs between opposing twins and would leak the twin's label.
    return prior.loss(r*paths,False),r,s.values[:,:,[0,2,3]]


def align(r,y,u,b,variant):
    assert not u.requires_grad and not b.requires_grad
    if variant=="sham":
        u=u.view(-1,2,*u.shape[1:]).flip(1).flatten(0,1).roll(-1,1)
        b=b.view(-1,2,*b.shape[1:]).flip(1).flatten(0,1)
    # Cross entropy on the six paths per query and squared residual on
    # deposits. Each term averaged over examples. No hidden-state target.
    ce=-(u*r.clamp_min(1e-12).log()).sum(-1).mean()
    deposit=(y-b).square().sum((1,2)).mean()
    return ce+deposit


def learned(parent,variant,i,steps=STEPS):
    net=Reader(parent,"frozen" if variant=="frozen" else "word")
    zero=check_initial(net,parent)
    count=sum(p.numel() for p in net.parameters())
    width=0 if net.add is None else net.add.numel()
    facts=dict(zero=zero,parameters=count,added=width,
           constants=sum(b.numel() for b in net.buffers()),words=len(task.practice_words()))
    if variant=="frozen":
        return net.eval().requires_grad_(False),facts,[]
    net.local.requires_grad_(False)
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=RATE,foreach=False)
    history=[]
    g=np.random.default_rng(task.SALT+i)
    lines=[]
    teachers=hashlib.sha256()
    evidence=hashlib.sha256()
    for step,(rows,mask) in enumerate(task.parent.episodes(i),1):
        evidence.update(repr(rows).encode())
        evidence.update(mask.numpy().tobytes())
        data=training_data(rows,None)
        opt.zero_grad(set_to_none=True)
        pairs=task.teacher(rows,g)
        teachers.update(repr(pairs).encode())
        with torch.no_grad():
            _,u,b=answer(parent,training_data(pairs,None),mask)
        main,r,y=answer(net,data,mask)
        secondary=align(r,y,u,b,variant)
        err=main+float(variant!="plain")*secondary
        err.backward()
        net.location.weight.grad[-1].zero_()
        net.location.bias.grad[-1].zero_()
        direct=float(net.add.grad.norm()) if net.add is not None else 0.
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        active=float(net.add.detach().norm()) if net.add is not None else 0.
        if step==1 and net.add is not None:
            assert direct>0 and active>0
        lines.append((float(err.detach()),float(norm),direct,float(main.detach()),float(secondary.detach()),
                     len(data[0])+len(data[2]),int(data[0][...,-1].sum()+data[2][...,-1].sum())))
        if step%100==0 or step==steps:
            loss,grad,drive,base,extra,views,words=np.sum(lines,axis=0)
            history.append(dict(step=step,n=len(lines),loss=loss/len(lines),norm=grad/len(lines),
              base=base/len(lines),match=extra/len(lines),teacher=teachers.hexdigest(),direct=drive/len(lines),strength=active,surfaces=int(views),tokens=int(words),seen=evidence.hexdigest()))
            lines=[]
        if step==steps:
            break
    assert step==steps and all(torch.isfinite(x).all() for x in net.parameters())
    assert all(torch.equal(a,b) for a,b in zip(parent.local.parameters(),net.local.parameters(),strict=True))
    assert torch.equal(parent.location.weight[-1],net.location.weight[-1])
    assert torch.equal(parent.location.bias[-1],net.location.bias[-1])
    return net.eval().requires_grad_(False),facts,history


@torch.no_grad()
def evaluate(net,head,w,variant):
    out={}
    for deck in task.PANELS:
        trials=task.scenarios(deck)
        table={}
        for test in (TESTS if variant=="paired" else TESTS[:1]):
            sig,anchor,p,v=act(net,trials,deck,test)
            if test in ("swap_query","no_query"):
                assert table["normal"]["state"]==anchor
            if test not in ("normal","bypass"):
                assert table["normal"]["intro"]==sig
            table[test]=dict(intro=sig,state=anchor,mask=readings(net,head,w,trials,p,v))
        out[deck]=table
    return out
