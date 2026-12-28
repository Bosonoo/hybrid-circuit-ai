"""BULKHEAD. One bounded modulation of the switch current inside the shared write."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rigging_cell as parent
from rigging_cell import prior,mix,key,torch,write
from bulkhead_cases import PRIOR,MODES,ARMS
from torch import nn
from torch.nn import functional as F


def pool(x,valid):
    assert x.shape[:2]==valid.shape and x.shape[2]==32 and valid.any(1).all()
    ave=(x*valid[:,:,None]).sum(1)/valid.sum(1,True)
    high=x.masked_fill(~valid[:,:,None],-1.e4).amax(1)
    return torch.cat((ave,high),1)


def currents(reader,seen):
    x,_,valid=seen
    h=reader.local(F.pad(x,(0,0,2,2)).unfold(1,5,1).flatten(2)).tanh()
    h=h+reader.mix(h).tanh()
    return pool(x[:,:,:32],valid),pool(h,valid)


class Charge(nn.Linear):
    def __init__(self,mode):
        assert mode in ARMS
        super().__init__(64,1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)
        self.mode=mode

    def forward(self,inputs):
        return super().forward(inputs[int(self.mode!="words")])


class System:
    def __init__(self,controls):
        self.key=key
        self.controls=controls

    def step(self,floor,layer,reader,bank,seen,past,reg,mode):
        if mode in PRIOR:return parent.step(floor,layer,reader,bank,seen,past,reg,mode)
        level=self.controls[mode](currents(reader,seen)).sigmoid()
        return pulse(floor,layer,reader,bank,seen,past,reg,level)


def pulse(floor,layer,reader,bank,seen,past,reg,level):
    assert level.shape==(len(bank),1)and level.min()>=0 and level.max()<=1
    orig,log=prior(floor,layer,reader,bank,seen,past,"conflict")
    _,_,_,echo,d,posted=log
    _,(base,cmd),details,post,prime,marks,gain,aux=orig
    read,held,signal=aux[5:]
    prob=details[0]
    mass=prob.sum(-1).clamp(0.,1.)
    a=key(seen)
    sim=(a@a.transpose(1,2)).clamp(0.,1.).square().square()
    pressure=(sim*mass[:,None,:]).amax(2)
    site=1.-(1.-held)*pressure
    q=(sim*posted.sum(1).clamp(0.,1.)[:,None,:]).amax(2)
    q=q*(a@bank[:,:,:a.size(-1)]).square().mean(-1).clamp(0.,1.)
    total=posted.sum((1,2))
    q=q*(2.*total/(total+prob.sum((1,2))).clamp_min(1.e-8)).clamp(0.,1.)[:,None]
    proposed=posted*site[:,:,None]*(1.-q)[:,:,None]
    held,w,permit=held*level,q*level,level
    protected=prob*(1.-w)[:,:,None]
    link=proposed*permit[:,:,None]
    assert held.min()>=0 and held.max()<=1 and protected.min()>=0 and link.min()>=0
    first,reg1=write(bank,reg,seen,protected,"register",held,True)
    primary=first+held[:,:,None]*(bank-first)
    after,r=write(primary,reg1,seen,link,"register",torch.zeros_like(held))
    reg=r
    response=mix(base,read,d,signal,echo,"knee")
    state=after,(response,cmd),details,post,prime,marks,gain,aux
    assert reg.isfinite().all()
    audit=dict(norm=(after-bank).square().sum((1,2)).sqrt(),trace=reg.flatten(1).norm(dim=1),
               permit=permit[:,0],held=held[:,0],primary=(protected*(1.-held)[:,:,None]).sum((1,2)),
               secondary=link.sum((1,2)))
    return state,reg,audit
