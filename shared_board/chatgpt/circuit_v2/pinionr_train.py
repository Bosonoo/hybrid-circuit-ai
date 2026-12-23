"""Fit electrical alignment before any held results. Both hands share the lesson."""
import torch
from torch import nn
import numpy as np
from pinionr_cell import wire

SALT=1487341
STEPS=512
RATE=.01
BATCH=256


class Adjust(nn.Module):
    def __init__(self):
        super().__init__()
        self.g=nn.Linear(6,32)
        self.r=nn.Linear(16,3)
        nn.init.zeros_(self.r.bias)
        nn.init.zeros_(self.r.weight)

    def forward(self,x):
        g,v=self.g(x).chunk(2,-1)
        return self.r(g.sigmoid()*v.tanh())

    def flat(self):
        return {k:v.detach().numpy().copy() for k,v in zip(("gate","offset","read","rest"),
                (self.g.weight,self.g.bias,self.r.weight,self.r.bias))}


def train(seed,mismatch):
    torch.manual_seed(SALT+seed)
    model=Adjust()
    g=torch.Generator().manual_seed(SALT+1771+seed)
    opt=torch.optim.Adam(model.parameters(),lr=RATE)
    history=[]
    for step in range(1,STEPS+1):
        delta=torch.randint(-5,6,(BATCH,2),generator=g).float()
        delta+=torch.rand(BATCH,2,generator=g)-.5
        proposed=(torch.randn(BATCH,2,generator=g)*.24).clamp(-1.,1.)
        down=torch.randint(2,(BATCH,1),generator=g).float()
        pressure=torch.rand(BATCH,1,generator=g)
        pressure=torch.where(down.bool(),pressure,.65+.35*pressure)
        x=torch.cat((delta/6.,proposed,pressure,down),1)
        hint=torch.cat((delta/6.-proposed,-pressure*down),1)
        permutation=torch.randperm(BATCH,generator=g)
        if mismatch:hint=hint[permutation]
        correction=model(x)
        if step==1:assert not correction.any()
        loss=(correction-hint).square().mean()
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        g0=float(model.g.weight.grad.norm())
        g1=float(model.r.weight.grad.norm())
        if step==1:assert g0==0 and g1>0
        if step==2:assert g0>0
        opt.step()
        if step in (1,2,4,8,16)or step%32==0:
            with torch.no_grad():
                base=torch.cat((proposed*6.,pressure),1).numpy()
                out=wire(model.flat(),base,delta.numpy(),down[:,0].numpy())
                gap=float(np.abs(out-model(x).numpy()).max())
            assert gap<1e-5
            history.append(dict(step=step,loss=float(loss.detach()),hidden=g0,read=g1,gap=gap))
    return model.flat(),history
