"""One REFRAIN transition. Only permissions on its existing RIVET deposits differ."""
from copy import deepcopy
import math
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_cell import norm
from book_pledge import speakers
from book_scan import scan
from refrain_cell import Refrain
from quarters_cases import ROUTES


def permission(logits,route,cut=False):
    """Four amperage factors in [0, 1], with exact full conduction at zero."""
    assert logits.shape[-1]==4 and route in ROUTES
    if route=="row":
        return torch.ones_like(logits)
    if route=="common":
        logits=logits.mean(-1,keepdim=True).expand_as(logits)
    if route=="near" and not cut:
        logits=logits+.25*torch.tanh(torch.roll(logits,1,-1))
    # Select the left derivative at zero. clamp_max returned a zero
    # derivative at equality on the local build, freezing this projection.
    return torch.where(logits<=0.,2.*torch.sigmoid(logits),1.)


class Bank(nn.Module):
    """Coefficient subset. No extra live state, stored sequences or learned answer port."""
    def __init__(self,base,route):
        super().__init__()
        assert route in ROUTES and base.rows==32 and base.width==192
        self.route=route
        self.cut=False
        self.contacts=deepcopy(base.contacts)
        self.address=deepcopy(base.address)
        self.rate=deepcopy(base.rate)
        self.slow=nn.Parameter(base.slow.detach().clone())
        self.couple=deepcopy(base.couple)
        self.enable=nn.Linear(base.d,4,bias=False)
        nn.init.zeros_(self.enable.weight)
        self.requires_grad_(True)
        if route=="row":
            self.enable.requires_grad_(False)

    def rates(self,drive,allowed):
        raw=self.enable(drive).float()
        limit=permission(raw,self.route,self.cut)
        alpha=torch.sigmoid(self.rate(drive).float()+self.slow)*allowed[:,:,None]
        return alpha*limit.repeat_interleave(8,-1),limit

    def deposit(self,body,drive,old,stim,tokens,bank):
        previous,owner=bank
        user=speakers(tokens,owner)
        allowed=(user>0.)&(tokens>=8)
        trigger=torch.tanh(self.contacts(drive).float())
        prior=torch.cat((old[:,None],drive[:,:-1]),1)
        event=torch.tanh(self.contacts(prior).float())
        alpha,_=self.rates(drive,allowed)
        loss=alpha*event.abs()
        hold=(1.-loss).masked_fill((tokens==0)[:,:,None],0.)*float(body.retain)
        hold=hold.unsqueeze(-1).expand(-1,-1,-1,body.width).flatten(2)
        aligned=body.embedding(body.related[tokens])[...,:body.width]*math.sqrt(body.d)
        value=torch.tanh(.66*norm(stim[...,:body.width]+aligned))
        incoming=((alpha*event).unsqueeze(-1)*value.unsqueeze(-2)).flatten(2)
        memory=scan(hold,incoming,previous,body.fast)
        return memory,trigger,(memory[:,-1].contiguous(),user[:,-1:].contiguous())


class Quarters(Refrain):
    """One network. Rebind the inherited paths, replacing the old coefficient subset."""
    def __init__(self,base,route):
        nn.Module.__init__(self)
        assert type(base) is Refrain and base.cycles==1 and base.retain and not base.silent
        assert all(not p.requires_grad for p in base.parameters())
        for key in ("d","depth","fast","retain","cycles","silent",
                    "embedding","layers","fan","probe","intensity","spread"):
            setattr(self,key,getattr(base,key))
        for key in ("related","support","grid","both"):
            self.register_buffer(key,getattr(base,key),persistent=False)
        self.bank=Bank(base,route)

    @property
    def address(self):
        return self.bank.address

    @property
    def couple(self):
        return self.bank.couple

    def deposit(self,drive,old,stim,tokens,bank):
        return self.bank.deposit(self,drive,old,stim,tokens,bank)

    @torch.no_grad()
    def prefix(self,tokens,previous):
        # Only for matched training in batches. The frozen prefix and
        # rolling owner panel are exactly common to every experimental arm.
        boundary=tokens.eq(0).unsqueeze(-1)
        stimulus=self.embedding(tokens)*math.sqrt(self.d)
        x=stimulus
        for j,l in enumerate(self.layers[:-1]):
            if j==2:
                drive=norm(x)
                panel,code,active,_=self.write(tokens,drive,previous[j][1],previous[-1],previous[-2][1])
            x,_=l(x,previous[j],boundary)
        v=norm(x)
        light=self.read(v,panel,code,active)
        return tokens,previous,boundary,stimulus,x,v,drive,light

    def suffix(self,frozen):
        tokens,previous,boundary,stimulus,x,v,drive,light=frozen
        memory,trigger,tail=self.deposit(drive,previous[2][1],stimulus,tokens,previous[-2])
        q=trigger+torch.tanh(self.address(v).float())
        q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+.25)
        n,t=tokens.shape
        echo=(memory.view(n,t,self.rows,self.width)*q.unsqueeze(-1)).sum(-2)
        echo=echo*torch.rsqrt(self.support+echo.square().mean(-1,keepdim=True))
        echo=F.pad(echo,(0,self.d-self.width))
        feed,out=torch.tanh(self.couple(v).float()).chunk(2,-1)
        x=x+feed*echo+self.spread(light).float()
        x,_=self.layers[-1](x,previous[-3],boundary)
        v=norm(x)+3.*out*echo
        same,twin=torch.tanh(self.intensity(v).float()).chunk(2,-1)
        direct=F.linear(v,self.embedding.weight)
        mixed=torch.cat((same*light,twin*light),-1)
        delta=F.linear(mixed,self.both)*(18./self.echo_width)
        return direct+delta,tail
