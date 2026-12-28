"""PLOTPOINT. The same author, texts, gestures and supervision with a redistribution of ordinary story loss."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_teach import (N,SLOTS,torch,F,u,ctl,recent,answer,serial,parallel,RATE,LOSS,
                           lab,parts_loss,packet as course)
from workorder_cell import apply_current
from plotpoint_sites import ARMS,SHARE,positions,pin


def packet(i,j,lex,s,device,arm):
    assert arm in ARMS
    data=course(i,j,lex,s,device,"vary")
    marks=positions(i,j,lex)
    n=len(marks[0])
    assert all(len(v)==n for v in marks)
    live=len(data[1][0])
    both=torch.tensor([v+[0]*(live-n)for v in marks],device=device,dtype=torch.int64)
    return (*data,both,ARMS.index(arm),pin(marks))


def relocate(obj,generic,marks,k):
    # Transfer a fixed fraction of only the marked stories' total loss weight.
    # A quiet/brief lesson gives exact prior behavior, even if there is no prose.
    pool=marks[2].bool()
    selected=marks[k]>0
    if not bool(pool.any()):
        assert not selected.any()
        return None
    assert selected.any()and (pool<=generic).all()and (selected<=pool).all()
    assert not ((marks[0]>0)&(marks[1]>0)).any()
    amount=SHARE*pool.sum()/(3.*generic.sum())
    return amount*(obj[selected].mean()-obj[pool].mean())


def step(net,part,opt,data,j):
    with lab.routed(net,"slow"):
        entry=update(net,part,opt,data,j,identity=j==1)
    norm=net.returning.weight.grad.norm()
    assert torch.isfinite(norm)and float(norm)>0.
    entry.update(return_grad=float(norm),return_norm=float(net.returning.weight.norm().detach()))
    return entry


def update(net,part,opt,packet,j,identity=False):
    x,(row,t,request,y,g),info,marker,marks,index,mask=packet
    for group,best in zip(opt.param_groups,RATE,strict=True):
        group["lr"]=best*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/ctl.STEPS))
    opt.zero_grad(set_to_none=True)
    sig,m,prior,electrical,enabled,begin=apply_current(net,x,info)
    assert enabled.sum()==len(t)and enabled[row,t].all()and torch.equal(begin[row,t]-1,request)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        original,_,v=u.voltage(net.writer,x,electrical)
    raw=original[row,t].float()
    signals=sig[row,request]
    last=x[row,t]
    features=answer(net,last,v[row,t],prior[row,request],signals,m[row,request])
    choice=parallel(net.treadle,*features)
    scores=recent.project(net.relay,choice,raw,signals)
    parts=[g==0,g==1,g>=2]
    obj=F.cross_entropy(scores,y,reduction="none")
    teach=F.cross_entropy(choice,g,reduction="none")
    main,branch=parts_loss(obj,teach,parts)
    assert ((marks[2]>0)<=((row<4)&(request==1))).all()
    correction=relocate(obj,parts[0],marks,index)
    if correction is not None:main=main+correction
    items=(main,F.cross_entropy(raw,y),branch)
    loss=sum(value*weight for value,weight in zip(items,LOSS,strict=True))
    assert torch.isfinite(loss)and torch.isfinite(scores).all()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if identity:
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(sum(float(p.grad.abs().sum())for p in block.parameters()if p.grad is not None)>0
                   for block in (part.writer.goal,part.writer.trace,part.writer.tail,part.relay,part.inlet))
    evidence={}
    if j in (1,100,110,320,640):
        with torch.no_grad():
            strict=serial(net.treadle,*features)
            exact=recent.project(net.relay,strict,raw,signals)
            evidence=dict(delta=float((choice-strict).abs().max()),
                          different=int((scores.argmax(1)!=exact.argmax(1)).sum()),
                          source_delta=int((choice.argmax(1)!=strict.argmax(1)).sum()))
    opt.step()
    matches=scores.argmax(1)==y
    role=(row<4)&(request==1)
    generic=g==0
    cur=generic&role
    rehearsal=generic&(row>=4)
    fields={}
    for label,mask1 in zip(ARMS,marks[:2],strict=True):
        for what,k in (("problem",1),("effect",2),("ending",3)):
            subset=mask1==k
            key=label+"_"+what
            fields[key]=int(subset.sum())
            fields[key+"_hit"]=int(matches[subset].sum())
    return dict(placement=mask,changing=int(marks[2].sum()),**fields,lesson=int(role.sum()),aligned=int(matches[role].sum()),
           plain=int(cur.sum()),written=int(matches[cur].sum()),
           rehearsal=int(rehearsal.sum()),retained=int(matches[rehearsal].sum()),
           j=j,samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),**evidence,
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))
