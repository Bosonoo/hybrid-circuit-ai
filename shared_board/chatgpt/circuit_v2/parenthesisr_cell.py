"""PARENTHESISR. One charge path at training and at test.
Memory contents never enter the line-feature or control-voltage computation.
"""
from pathlib import Path
import sys
import hashlib
import math
from collections import defaultdict
import torch
from torch import nn
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesisr_cases as task
from parenthesisr_cases import body
import parenthesis_cell as frozen
from parenthesis_cell import State,unfold
from sourcebook_learn import training_data
from seating_learn import loss


class Cautious(body.Cell):
    def __init__(self,kind,arm):
        super().__init__(kind)
        assert arm in task.REPORT
        self.arm=arm
        if arm in ("shared","rows","exchange"):
            self.permission=nn.Linear(body.LEX*3+2*self.width,body.ROWS)
            nn.init.zeros_(self.permission.weight)
            nn.init.zeros_(self.permission.bias)

    def rate(self,z,v,prior):
        orig=self.hold(v).sigmoid()
        if self.arm in ("ordinary","frozen"):
            return orig
        raw=self.permission(torch.cat((z,prior,v),1))
        if self.arm=="shared":
            raw=raw.mean(1,keepdim=True)
        if self.arm=="exchange":
            raw=torch.roll(raw,1,dims=1)
        # Equal to the parent at zero, never faster. Half open at -log(3)/4.
        return orig*(2.*torch.sigmoid(4.*raw)).clamp_max(1.)

    def charge(self,observed,attention,values,source,s):
        v=self.pulse(observed,source,s.volts)
        delta=self.rate(observed,v,s.volts).unsqueeze(-1)
        pressure=torch.bmm(attention[:,:body.ROWS],values)
        return State(v,s.values+delta*(pressure-s.values))

    def tick(self,x,values,source,s):
        z,a=self.sense(x)
        receipt=self.charge(z,a,values,source,s)
        r=self.read(receipt.volts).softmax(-1)
        return receipt,r,torch.bmm(r[:,None,2:],s.values).squeeze(1)


def build(original,arm):
    net=Cautious(original.kind,arm)
    keys=net.load_state_dict(original.state_dict(),strict=False)
    extra=["permission.weight","permission.bias"] if hasattr(net,"permission") else []
    assert keys.missing_keys==extra and not keys.unexpected_keys
    return net.requires_grad_(False).eval()


def check(original,net):
    for name,p in original.named_parameters():
        if net.arm=="ordinary" and name.startswith("hold."):
            continue
        assert torch.equal(net.get_parameter(name),p)


def training(net):
    assert net.arm in ("ordinary","shared","rows")
    if net.arm=="ordinary":
        layer=net.hold
    else:
        layer=net.permission
        nn.init.constant_(layer.bias,-math.log(3.)/4.)
    return list(layer.requires_grad_(True).parameters())


def objective(net,items):
    x,counts,q,ordinary=training_data(items,None)
    b,d=counts.shape[:2]
    # Only the observed words and prior controller state enter a write gate.
    z,a=net.sense(x)
    z=z.reshape(b,d,-1)
    a=a.reshape(b,d,body.ROWS+1,body.LIMIT)
    s=net.empty(b,5)
    for k in range(d-1):
        channel=body.SELF if k in (0,2) else body.OWNER
        s=net.charge(z[:,k],a[:,k],counts[:,k],channel,s)
    shown=torch.bmm(a[:,-1,body.ROWS:],counts[:,-1]).squeeze(1)
    cue=net.sense(q)[0]
    read=net.decide(cue,unfold(s,5)).reshape(b,5,-1)
    # These five projections of correct spelling mass are only for the loss.
    paths=torch.cat((ordinary.unsqueeze(2),shown.unsqueeze(2),s.values.transpose(1,2)),2)
    return loss(read*paths,False),len(x)+len(q),int(x[...,-1].sum()+q[...,-1].sum())


def update(net,batch):
    pieces=defaultdict(list)
    for t in batch:
        pieces[len(t.history)].append(t)
    terms=[]
    surfaces=words=0
    for items in pieces.values():
        f,n,q=objective(net,items)
        terms.append(f*len(items))
        surfaces+=n
        words+=q
    return sum(terms)/len(batch),surfaces,words


def fit(original,net,i,steps=task.STEPS):
    train=training(net)
    opt=torch.optim.Adam(train,lr=task.RATE,foreach=False)
    travel=hashlib.sha256()
    capture=[]
    log=[]
    before=[p.detach().clone() for p in train]
    for u,batch in enumerate(task.batches(i,steps),1):
        opt.zero_grad(set_to_none=True)
        travel.update(repr(batch).encode())
        objective,n,q=update(net,batch)
        objective.backward()
        g=torch.nn.utils.clip_grad_norm_(train,1.,error_if_nonfinite=True)
        opt.step()
        capture.append([float(objective.detach()),float(g),n,q])
        if u%100==0 or u in (1,steps):
            m=len(capture)
            error,norm,lines,words=np.array(capture).sum(0)
            diff=sum((x.detach()-y).double().square().sum() for x,y in zip(train,before,strict=True))
            log.append(dict(updates=u,period=m,batch=task.BATCH,error=float(error/m),
                    grad=float(norm/m),travel=float(diff.sqrt()),lines=int(lines),words=int(words),
                    exposure=travel.hexdigest()))
            capture=[]
    assert u==steps and all(torch.isfinite(x).all() for x in train)
    check(original,net)
    return net.requires_grad_(False).eval(),log
