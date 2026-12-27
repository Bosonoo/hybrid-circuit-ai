"""HEIRLOOM. Teach the same stories while retaining the earlier 17-way response distribution."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playhouse_teach import (torch,nn,F,u,ctl,c,recent,N,SLOTS,apply_current,answer,parallel,serial,
                             RATE,LOSS,PINS,PASSES,packet,check_manifest)
ARMS=("fixed","anchor")
TEMP=2.
FACTOR=1.


def brief(row,request,g):
    # Training labels only. Include a positive spelling and its actual terminal.
    at=row*SLOTS+request
    zeros=torch.zeros(N*SLOTS,dtype=torch.long,device=at.device)
    def found(y):return zeros.scatter_add(0,at,y.long())[at]>0
    return found(g>=2)&~found(g==0)


def match(x,teacher,keep):
    assert x.size(1)==17 and x.shape==teacher.shape and keep.shape==x.shape[:1]
    # At the second update a nonzero displacement can give a small negative
    # fp32 KL. Keep only this cancellation-sensitive term in double precision.
    older=F.log_softmax(teacher.detach()[keep].double()/TEMP,1)
    now=F.log_softmax(x[keep].double()/TEMP,1)
    return (older.exp()*(older-now)).sum(1).mean()*TEMP**2


def margin(x,g,selected):
    # Positive on a preferred correct letter over stop. Negative on a premature stop.
    pos=selected&(g>=2)
    yes=x.gather(1,g[:,None]).squeeze(1)
    return float((yes-x[:,1])[pos].detach().mean())


def step(net,part,opt,packet,j,arm,teacher,identity=False):
    x,(row,t,request,y,g),info,marker=packet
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
    short=brief(row,request,g)
    assert short.any()and (short&(g==1)).any()
    with torch.no_grad():
        parent=recent.features(teacher,v[row,t].detach(),last,signals,m[row,request])
        earlier=parallel(net.treadle,parent,*features[1:])
    if j==1 or arm=="fixed":assert torch.equal(choice,earlier)
    move=match(choice,earlier,short)
    scores=recent.project(net.relay,choice,raw,signals)
    parts=[g==0,g==1,g>=2]
    obj=F.cross_entropy(scores,y,reduction="none")
    teach=F.cross_entropy(choice,g,reduction="none")
    main=sum(obj[p].mean()for p in parts)/3
    branch=sum(teach[p].mean()for p in parts)/3
    items=(main,F.cross_entropy(raw,y),branch)
    loss=sum(value*weight for value,weight in zip(items,LOSS,strict=True))
    if arm=="anchor":loss=loss+FACTOR*move
    assert torch.isfinite(move)and move>=-1.e-5
    assert torch.isfinite(loss)and torch.isfinite(scores).all()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if identity:
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(sum(float(p.grad.abs().sum())for p in block.parameters()if p.grad is not None)>0
                   for block in (part.writer.goal,part.writer.trace,part.writer.tail,part.relay,part.inlet)
                   if any(p.requires_grad for p in block.parameters()))
    assert all(u.grad is None for u in teacher.parameters())
    if arm=="fixed":assert all(v.grad is None for v in part.relay.parameters())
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
    top=choice.detach().argmax(1)
    exact=short&(g==1)
    live=short&(g>=2)
    return dict(j=j,match=float(move.detach()),gap=margin(choice,g,short),old=margin(earlier,g,short),
           short=int(short.sum()),stops=int(exact.sum()),early=int((live&(top==1)).sum()),
           past=int((exact&(top!=1)).sum()),right=int((short&(top==g)).sum()),samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),**evidence,
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))
