"""One unmodified OPEN with either full or truncated temporal derivatives."""
from pathlib import Path
import sys
import math
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
import briar_deck as d
from briar_deck import c
from seafold_trial import proof,detach
import seafold_wire as w

ARMS = ("short", "whole", "emphasis")
CHUNK = 256
N = c.STEPS
RATE = .0003
PART = .1
LIMIT = 13 * 2**29
PLANS = (
    "7264886d69c194d5ed183a899c80e40671579f49a6cce017614455a940f8c951",
    "765fa71b7cc22495db3ddb672a23b71ed5d50e2672582674dd58b9a8d25e7219",
    "0f96cef45a188537536552c4ae2e9167f5a65f9cd82c30cddb6672b406ac3445",
)


def fade(j):
    assert 1<=j<=N
    p = max(j-50,0)/(N-50)
    return RATE * min(j/50,1.) * (.1+.45*(1.+math.cos(math.pi*p)))


def groups(net,pref):
    chosen=set(map(id,pref.parameters()))
    fast=list(pref.parameters())
    slow=[p for p in net.parameters() if id(p) not in chosen]
    assert len(fast)+len(slow)==sum(1 for _ in net.parameters())
    assert sum(p.numel() for p in fast)==w.CHANGE
    assert sum(p.numel() for p in fast+slow)==w.AMOUNT
    assert all(v.requires_grad for v in fast+slow)
    return fast, slow


def opt(net,pref):
    fast,slow=groups(net,pref)
    return torch.optim.Adam([dict(params=fast,lr=RATE),dict(params=slow,lr=RATE*PART)],
                            foreach=False)


def weights(labels,focus,arm):
    """50% to both stories jointly. 25% each to short requests and old practice."""
    active = labels.ne(-100).float()
    held = active * (1.+(3. if arm=="emphasis" else 0.)*focus.float())
    return torch.cat([.5*held[:2]/held[:2].sum(),
                      .25*held[2:3]/held[2:3].sum(),
                      .25*held[3:]/held[3:].sum()],0)


def piece(logits, target):
    return F.cross_entropy(logits.float().flatten(0,1),target.flatten(),
                           reduction="none",ignore_index=-100).view_as(target)


def run(net,x,y,focus,arm):
    assert arm in ARMS and x.shape==y.shape==focus.shape==(4,c.WIDTH)
    # Every row starts with a task boundary. Chunks within a dialogue never reset here.
    state=net.initial(len(x))
    losses=[]
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=x.is_cuda):
        for j in range(0,c.WIDTH,CHUNK):
            if j and arm=="short":
                state=detach(state)
            index=slice(j,j+CHUNK)
            logits,state=net(x[:,index].contiguous(),state)
            losses.append(piece(logits,y[:,index]))
    loss=torch.cat(losses,1)
    coeff=weights(y,focus,arm)
    individual=loss.sum(1)/y.ne(-100).sum(1)
    return (loss*coeff).sum(), individual.detach(), detach(state)


def tape(state):
    return w.stamp([[w.stamp([str(v.dtype),list(v.shape)]),
                    hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()]
                   for g in state for v in g])


def across(net,x,y,e,mode):
    """Apply a zero drive to the first chunk. Only the second chunk's event has a loss."""
    assert mode in ("short","whole","reset")
    dev=x.device
    first=x[:2,:CHUNK].contiguous()
    latter=x[:2,CHUNK:2*CHUNK].contiguous()
    if mode=="reset":
        latter=latter.clone()
        latter[:,0]=0
    source=torch.zeros(2,CHUNK,net.embedding.weight.shape[-1],device=dev,requires_grad=True)
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=x.is_cuda):
        before,st=net(first,net.initial(2),source)
        signal=detach(st) if mode=="short" else st
        after,tail=net(latter,signal)
        # Only supervised event pieces during the second chunk. Short replies
        # follow the story. The teacher never sends the label to the circuit.
        yy=y[:2,CHUNK:2*CHUNK].contiguous()
        mask=e[:2,CHUNK:2*CHUNK].float()
        assert mask.sum()>0
        cost=(piece(after,yy)*mask).sum()/mask.sum()
    g=torch.autograd.grad(cost,source,allow_unused=True)[0]
    if g is None:g=torch.zeros_like(source)
    assert torch.isfinite(g).all() and torch.isfinite(cost)
    # First owner segment only. This segment ends before the earlier assistant reply.
    request=(first==2).long().cumsum(1)==0
    req=g.masked_fill(~request.unsqueeze(-1),0.)
    proof=tape(((before,after),)+tail)
    return dict(norm=float(g.double().norm()),request=float(req.double().norm()),
                count=int(g.count_nonzero()),loss=float(cost.detach()),signal=proof)


def temporal_check(net,x,y,e):
    checks={v:across(net,x,y,e,v) for v in ("whole","short","reset")}
    assert checks["short"]["signal"]==checks["whole"]["signal"]
    assert checks["short"]["loss"]==checks["whole"]["loss"]
    assert checks["whole"]["norm"]>0.
    assert checks["short"]["count"]==checks["reset"]["count"]==0
    # Change one *future* input only. Earlier outputs must stay bitwise invariant.
    with torch.no_grad():
        inp=x[:2,:CHUNK].contiguous()
        other=inp.clone()
        other[:,-1]=other[:,-1].sub(7).remainder(net.embedding.weight.size(0)-8).add(8)
        a,_=net(inp,net.initial(2))
        b,_=net(other,net.initial(2))
        assert torch.equal(a[:,:-1],b[:,:-1]) and not torch.equal(a[:,-1],b[:,-1])
        checks["earlier"]=tape(((a[:,:-1],),))
    return checks


class Graph:
    """Replay one actual loss and its backward pass. Keep Adam and checks eager."""
    def __init__(self,net,opt,x,y,e,arm):
        self.net=net
        self.opt=opt
        self.arg=[v.clone() for v in (x,y,e)]
        self.arm=arm
        self.graph=torch.cuda.CUDAGraph()
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                q,means,st=run(net,*self.arg,arm)
                q.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
            reference=(float(q.detach()),means.tolist(),float(norm),tape(st))
            grad=[v.grad.clone() if v.grad is not None else None for v in self.net.parameters()]
            del q,means,st,norm
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph,stream=self.stream):
            val,self.means,self.tail=run(net,*self.arg,arm)
            val.backward()
            self.norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=False)
        self.loss=val.detach()
        self.refs=[v.grad for v in net.parameters()]
        self.graph.replay()
        check=(float(self.loss),self.means.tolist(),float(self.norm),tape(self.tail))
        assert reference==check
        assert all((g is a is None)or(g is not None and a is not None and torch.equal(g,a))
                   for g,a in zip(grad,self.refs,strict=True))
        self.eligible=sum(p.numel() for p in self.refs if p is not None)
        # Forward/backward replay must not accumulate gradients.
        self.graph.replay()
        assert all((g is a is None)or torch.equal(g,a) for g,a in zip(grad,self.refs,strict=True))
        del grad
        self.control=dict(capture=w.stamp(check),eligible=self.eligible,parity=1)

    def tick(self,j,x,y,e):
        rate=fade(j)
        self.opt.param_groups[0]["lr"]=rate
        self.opt.param_groups[1]["lr"]=rate*PART
        for target,value in zip(self.arg,(x,y,e),strict=True):
            target.copy_(value)
        self.graph.replay()
        loss,norm=float(self.loss),float(self.norm)
        sums=self.means.tolist()
        assert all(math.isfinite(u) for u in (loss,norm,*sums))
        assert all(v.grad is r for v,r in zip(self.net.parameters(),self.refs,strict=True))
        body=dict(step=j,lr=rate,lower=rate*PART,loss=loss,norm=norm,source=sums)
        if j in (1,100,110,N):
            body["active"]=[sum(int(p.grad.count_nonzero()) for p in group["params"]
                            if p.grad is not None) for group in self.opt.param_groups]
            assert min(body["active"])>0
        self.opt.step()
        if j==1 or 100<=j<=110 or j==N:
            body["proof"]=proof(self.net,self.opt,self.tail)
        return body,self.tail
