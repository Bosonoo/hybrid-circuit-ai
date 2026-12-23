"""RELAYTIME. A causal halt gate for the two-stage BRIDGEWORK reader."""
from pathlib import Path
import sys
import math
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from relaytime_cases import DEPTH,COST

WIDTH=16
LENGTH=8


class Stop(nn.Module):
    """Take one more relay or let the current answer reach the writer."""
    def __init__(self,blind=False):
        super().__init__()
        self.blind=blind
        self.layer=nn.Sequential(nn.Linear(WIDTH+LENGTH,12),nn.Tanh(),nn.Linear(12,1))

    def forward(self,x):
        if self.blind:
            x=torch.cat((torch.zeros_like(x[...,:WIDTH]),x[...,WIDTH:]),-1)
        return self.layer(x).squeeze(-1).sigmoid()


def risk(p,loss):
    # The final deadline forces a stop. Only this training objective sees
    # the values farther down the schedule. The gate has no future inputs.
    assert p.shape==loss.shape and p.shape[1]==DEPTH
    remaining=loss[:,-1]+COST
    for j in range(DEPTH-2,-1,-1):
        remaining=COST+p[:,j]*loss[:,j]+(1-p[:,j])*remaining
    return remaining.mean()


def begin(bank,m,r):
    assert bank.recent and not bank.pooled
    s=m[:,0]
    w=m[:,1:]
    w=w-torch.diag_embed(w.diagonal(dim1=1,dim2=2))
    near=r+.1*s
    v=near*(s.sum(-1,keepdim=True)/near.sum(-1,keepdim=True).clamp_min(1.e-7))
    q=(v@bank.query).softmax(-1)
    first=(w@bank.drive.tanh()).tanh()
    return w,q,first,first,torch.zeros_like(s)


def pass_once(bank,state,d):
    assert 1<=d<=DEPTH
    w,q,first,last,old=state
    current=first if d==1 else (w@(last*bank.relay.tanh())).tanh()
    a=(torch.cat((first,current),2)*q[:,None]).sum(-1)
    drive=9.*(a+a@bank.mix)
    v=drive.softmax(1)
    top=v.topk(2).values
    previous=torch.zeros_like(current) if d==1 else last
    change=(current-previous).abs()
    entropy=-(v*drive.log_softmax(1)).sum(1)/math.log(v.size(1))
    evidence=torch.stack([top[:,0],top[:,0]-top[:,1],entropy,
        (v-old).abs().sum(1),change.mean((1,2)),change.amax((1,2)),
        (v.argmax(1)==old.argmax(1)).to(v.dtype)*(d>1),
        v.new_full((len(v),),d/DEPTH)],1)
    return (w,q,first,current,v),drive,torch.cat((q,evidence),1)


def trajectory(bank,m,r):
    state=begin(bank,m,r)
    values=[]
    trace=[]
    for d in range(1,DEPTH+1):
        state,drive,f=pass_once(bank,state,d)
        values.append(drive)
        trace.append(f)
    return torch.stack(values,1),torch.stack(trace,1)


def position(p):
    stop=p>=.5
    stop[:,-1]=True
    return stop.long().argmax(1)+1


def until(bank,m,r,gate):
    # Genuine early exit. Remove stopped rows completely. No changes to m.
    live=torch.arange(len(r))
    state=begin(bank,m,r)
    n=torch.zeros_like(live)
    value=torch.empty_like(r)
    used=0
    for d in range(1,DEPTH+1):
        used+=len(live)
        state,drive,f=pass_once(bank,state,d)
        final=(gate(f)>=.5) if d<DEPTH else torch.ones_like(live,dtype=torch.bool)
        n[live[final]]=d
        value[live[final]]=drive[final]
        live=live[~final]
        if not len(live):break
        state=tuple(x[~final]for x in state)
    assert not len(live) and used==int(n.sum())
    return value,n


def output(net,base,tail,mass,gate,length):
    # No target prefix. Keep all 4096 natural outputs in contention.
    from bridgework_cell import accept
    alive=torch.ones(len(base),dtype=torch.bool)
    ids=torch.full((len(base),length),-1,dtype=torch.long)
    logs=base.new_zeros(len(base),length)
    state=tail,mass*gate
    for k in range(length):
        added,chosen,nxt,after=net.step(base,state,k)
        assert torch.isfinite(added).all()
        ids[alive,k]=chosen[alive]
        logs[alive,k]=added.log_softmax(1)[alive,chosen[alive]]
        alive&=chosen.ne(3)
        if not alive.any():break
        state=accept(state,after,alive)
        base=nxt
    return ids,logs
