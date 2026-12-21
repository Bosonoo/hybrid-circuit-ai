"""Use only the writer's own provisional field. No observer answer or page enters the transfer."""
import copy
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from notepad_cell import FIELD,Memory,STEPS
from wholeword_cell import GAIN
from earmark_cell import Earmark
from doorway_cell import THRESHOLD

WIDTH=24
STATS=9


class View(NamedTuple):
    context:torch.Tensor
    menu:torch.Tensor
    confidence:torch.Tensor


def confidence(pressure,logp,alphabet,mask):
    """Marginal before feedback. Mask the mixture, not each path separately.

    No sampled proof, future letters, ordinary body next scores or discussion
    labels. This is a proxy, not the full answer probability.
    """
    assert pressure.shape[1:]==(STEPS,8,16) and logp.shape==(len(pressure),8)
    logits=GAIN*F.linear(pressure,alphabet)
    pred=torch.einsum("btpv,bp->btv",logits.softmax(-1),logp.softmax(-1))
    pred=pred*mask
    mass=pred.sum(-1,keepdim=True)
    if not bool((mass>0.).all()):
        # Saturated logits can underflow on an allowed symbol.
        scores=logits.log_softmax(-1)+logp.log_softmax(-1)[:,None,:,None]
        pred=scores.logsumexp(-2).masked_fill(~mask,-torch.inf).softmax(-1)
    else:
        pred=pred/mass
    top=pred.topk(2,-1).values
    peak,other=top.unbind(-1)
    stop=pred[...,3]
    alive=F.pad((1.-stop).cumprod(1)[:,:-1],(1,0),value=1.)
    total=alive.sum(-1)
    def mean(y):
        return (y*alive).sum(-1)/total
    avg=mean(peak)
    uncertainty=-torch.special.xlogy(pred,pred).sum(-1)/math.log(pred.shape[-1])
    field=(pressure.square().mean(-1)*logp.softmax(-1)[:,None]).sum(-1)
    return torch.stack((avg,mean(uncertainty),mean(peak-other),
             mean(pred.square().sum(-1)),mean((peak-avg[:,None]).square()),
             ((1.-peak)*alive).amax(-1),total/STEPS,(stop*alive).sum(-1),
             mean(field).log1p()),-1)


def sense(net,levels,history):
    v=Memory(*history[-1][:-1])
    p,delta=net.change.at(v.recent)
    assert torch.equal(p,history[-1][-1]) and not bool(v.index.any())
    c=confidence(v.read[:,:,None]+delta,p,net.region.alphabet,net.port.mask)
    return View(v.recent,levels[None],c)


def transfer(menu,logit):
    """Only an existing action at or above the normal threshold is eligible."""
    a,b,w,f=menu.unbind(-1)
    awake=(a>=THRESHOLD)|(f>=THRESHOLD)
    d=(.5*logit).tanh()
    change=awake*(d.clamp_min(0.)*a+d.clamp_max(0.)*f)
    return torch.stack((a-change,b,w,f+change),1)


class Readiness(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in ("signal","context","shuffled")
        self.mode=mode
        self.join=nn.Linear(FIELD+4+STATS,WIDTH)
        self.returning=nn.Linear(WIDTH,1)
        nn.init.zeros_(self.returning.weight)
        nn.init.zeros_(self.returning.bias)

    def forward(self,look):
        z,prior,s=look
        if self.mode=="context":
            s=0.*s
        h=torch.cat((z,prior,3.*s),1)
        score=self.returning(self.join(h).tanh())[:,0]
        return transfer(prior,score),score


class Desk(Earmark):
    def __init__(self,base,field):
        super().__init__(base,base.field,True)
        assert base.linked
        self.decision=field

    def scan(self,raw,history,view):
        menu,tail=super().scan(raw,history,view)
        if view or not history:
            return menu,tail
        look=sense(self,menu,tail)
        return self.decision(look)[0][0],tail


def attach(w,field):
    from afterimage_cell import Retina
    target=copy.copy(w.desk)
    target.net=Desk(w.net,field).eval().requires_grad_(False)
    return Retina(target,True)
