"""LONGKEEL. Same losses and electrical trajectory as PLAYROOM with a fourth optimizer group."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playroom_teach import (lab,u,recent,targets,direct,answer,serial,parallel,apply_current,
                            torch,F,fingerprint,RATE,LOSS,ctl,N,packet,q)
RATES=(*RATE,.00001)


def step(net,part,opt,data,j):
    with lab.routed(net,"slow"):
        entry=update(net,part,opt,data,j,identity=j==1)
    norm=net.returning.weight.grad.norm()
    assert torch.isfinite(norm)and float(norm)>0.
    entry.update(return_grad=float(norm),return_norm=float(net.returning.weight.norm().detach()))
    return entry


def update(net,part,opt,packet,j,identity=False):
    x,(row,t,request,y,g),info,marker,arm=packet
    for group,best in zip(opt.param_groups,RATES,strict=True):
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
    physical=targets(row,request,j)
    items=direct(obj,teach,F.cross_entropy(raw,y,reduction="none"),parts,physical,arm)
    loss=sum(value*weight for value,weight in zip(items,LOSS,strict=True))
    assert torch.isfinite(loss)and torch.isfinite(scores).all()
    loss.backward()
    with torch.no_grad():
        strength=torch.stack([torch.stack([p.grad.detach().float().norm()for p in layer.parameters()]).norm()
                              for layer in part.writer.lower])
        assert torch.isfinite(strength).all()
        if identity:assert strength.min()>0.
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if identity:
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(sum(float(p.grad.abs().sum())for p in block.parameters()if p.grad is not None)>0
                   for block in (part.writer.goal,part.writer.trace,part.writer.tail,part.relay,part.inlet))
    evidence=dict(earliest=float(strength[0]),weakest=float(strength.min()),additional=float(strength.norm()))
    if j in (1,100,110,320,640):
        with torch.no_grad():
            strict=serial(net.treadle,*features)
            exact=recent.project(net.relay,strict,raw,signals)
            evidence.update(delta=float((choice-strict).abs().max()),
                          different=int((scores.argmax(1)!=exact.argmax(1)).sum()),
                          source_delta=int((choice.argmax(1)!=strict.argmax(1)).sum()))
    if j in (1,640)or 100<=j<=110:
        evidence["gradients"]=fingerprint({name:par.grad for name,par in part.named_parameters()
                                            if par.grad is not None})
    opt.step()
    matches=scores.argmax(1)==y
    width=2 if q.extra(j)else 4
    role=(row<width)&(request==1)
    generic=g==0
    cur=generic&role
    rehearsal=generic&(row>=4)
    return dict(ordinary=int(physical.sum()),joint=int(matches[physical].sum()),
           lesson=int(role.sum()),aligned=int(matches[role].sum()),
           plain=int(cur.sum()),written=int(matches[cur].sum()),
           rehearsal=int(rehearsal.sum()),retained=int(matches[rehearsal].sum()),
           j=j,samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),**evidence,
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))
