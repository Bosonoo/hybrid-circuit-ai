"""PINWIRE. Autonomous finite-population scores on the fixed lane families."""
from decimal import Decimal as D, localcontext
from pathlib import Path
import math
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinwire_certify as audit
import pinwire_reference as ref
from pinwire_jet import histories,bits
from smoothwire import layers

TOL=1e-6
CHECK=96


def orders(r):
    width=2*r+2
    return sorted({width}|{6*2**j for j in range(9) if 6*2**j>=width})


def cues(r,idx,n):
    count=len(idx)
    assert n>=2*r+2
    t=4*(2*r+1)
    v=torch.zeros(t,count,n,6,dtype=torch.float64)
    y=torch.zeros(2*r+1,count,dtype=torch.long)
    v[3::4,:,:,5]=1
    v[:3,:,:,2]=1
    for a,j in enumerate(idx):
        start,pairs=layers(r,"even",bits(r,j))
        v[:3,a,start,0]=1
        y[0,a]=start
        now=start
        for s,(i,k) in enumerate(pairs,1):
            v[4*s:4*s+3,a,(i,k),1]=1
            v[4*s:4*s+3,a,:,3]=1
            if now in (i,k):
                now=i+k-now
            y[s,a]=now
        assert now==2*r+(j.bit_count()%2)
    assert torch.all(v[:3,:,:,0].sum(-1)==1)
    assert torch.all(v[4::4,:,:,1].sum(-1)==2)
    return v,y


def trajectory(net,view,n=None):
    # When grouping, an extra site stands for every inactive copy, even
    # if its fitted mass at the requested n is zero.
    state=view.new_zeros(view.shape[1:3])
    h=state[:,:1]
    steps=[]
    for cue in view:
        if n is None:
            m=state.mean(1,keepdim=True)
        else:
            rest=n+1-state.shape[1]
            assert rest>=0
            m=(state[:,:-1].sum(1,keepdim=True)+rest*state[:,-1:])/n
        state=net.p(state,m.expand_as(state),h,cue)
        h=h+.9*(m-h)
        steps.append(12*state)
    v=torch.stack(steps)
    assert torch.isfinite(v).all()
    return v


def choices(z,y):
    scores=z[3::4]
    top,idx=scores.topk(2,dim=2)
    wins=idx[:,:,0].clone()
    wins[top[:,:,0]-top[:,:,1]<=TOL]=-1
    true=scores.gather(-1,y.unsqueeze(-1))[:,:,0]
    other=torch.where(idx[:,:,0]==y,top[:,:,1],top[:,:,0])
    assert torch.equal(true-other>TOL,wins==y)
    return wins


def trace(net,view,n,r,y):
    # At most two copies of a background score suffice to test ties.
    small=trajectory(net,view,n)
    w=2*r+2
    k=n-w
    kept=small[:,:,:w]
    if k:
        kept=torch.cat([kept,small[:,:,-1:].expand(-1,-1,min(2,k))],dim=-1)
    winners=choices(kept,y)
    if n<=CHECK:
        actual=torch.cat([view[:,:,:w],view[:,:,-1:].expand(-1,-1,k,-1)],dim=2)
        explicit=trajectory(net,actual)
        if n==6:
            a=torch.cat([actual[:,:,:,0],actual[:,:,:,1],actual[:,:,0,2:]],dim=2)
            original,state=net.flow(a)
            assert torch.equal(explicit,original)
        distance=(kept-explicit[:,:,:kept.shape[2]]).abs().max().item()
        assert distance<1e-8 and torch.equal(winners,choices(explicit,y))
        if k>1:
            assert (explicit[:,:,w:]-explicit[:,:,w:w+1]).abs().max().item()<1e-9
    return small[-1,:,w-2]-small[-1,:,w-1],winners


def code(row):
    return "".join("abcdefghijkx"[k] for k in row)


def grade(net,tag,r,n,rev):
    idx=list(histories(r,rev))
    view,y=cues(r,idx,2*r+3)
    # One row at a time. Moving a history to another SIMD lane can change
    # the last binary64 digits of the gap, even in deterministic mode.
    answers=[trace(net,view[:,i:i+1].contiguous(),n,r,y[:,i:i+1].contiguous())
             for i in range(len(idx))]
    delta=torch.cat([a for a,b in answers],dim=0)
    wins=torch.cat([b for a,b in answers],dim=1)
    # An independent real-arithmetic approximation for each signed gap.
    independent,con=ref.audit(net,r,n=n,reverse=not rev)
    data=[]
    obs=[]
    for col,j in enumerate(idx):
        with localcontext() as ctx:
            ctx.prec=ref.PRECISION
            raw=delta[col].item()*((-1)**j.bit_count())
            exact=independent[j][0]*((-1)**j.bit_count())
            assert abs(float(exact)-raw)<1.e-8
            assert (raw>TOL)==(exact>D("1e-6"))
            assert (raw< -TOL)==(exact<D("-1e-6"))
        obs.append(raw)
        truth=code(y[:,col])
        answer=code(wins[:,col])
        correct=int(answer[-1]==truth[-1])
        assert not correct or raw>TOL
        data.append(dict(**tag,r=r,n=n,j=j,truth=truth,top=answer,
                         pair=int(raw>TOL),final=correct,through=int(truth==answer),
                         gap=format(raw,".16e"),reference=format(exact,".27e")))
    avg=math.fsum(obs)/len(obs)
    assert abs(float(con[0])-avg)<1.e-8
    return data,dict(**tag,r=r,n=n,rows=len(data),
                     pair=sum(a['pair'] for a in data),
                     final=sum(a['final'] for a in data),
                     through=sum(a['through'] for a in data),
                     worst=format(min(obs),".16e"),
                     mean=format(avg,".16e"),reference=format(con[0],".27e"),
                     explicit=int(n<=CHECK))


@torch.no_grad()
def run(cfg):
    audit.guard(cfg,3600)
    frame={}
    panels=[]
    for tag,net in audit.models(cfg):
        net.double()
        for r in sorted(audit.ORDERS,reverse=cfg.reverse):
            for n in sorted(orders(r),reverse=cfg.reverse):
                audit.guard(cfg,3600)
                data,rec=grade(net,tag,r,n,cfg.reverse)
                frame.setdefault(r,[]).extend(data)
                panels.append(rec)
        print(tag,round(time.monotonic()-audit.old.START,3),flush=True)
    audit.guard(cfg,3600)
    for r,rows in sorted(frame.items()):
        audit.save(cfg,"finite_"+str(r),rows)
    audit.save(cfg,"width",panels)
    audit.guard(cfg,3600)


if __name__=="__main__":
    run(audit.parse(__doc__))
