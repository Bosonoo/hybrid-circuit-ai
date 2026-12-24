"""FLYTALE. Exchangeable person currents preceding the frozen relay within one tick."""
import torch
from torch import nn
from torch.nn import functional as F
import flytale_cases as d

RC=24
EYE=d.ALPHABET+1
def count(h,arm):
    return ((EYE+h+1)*2*h if arm=="rc"else(EYE+h+2)*3*h)+(h+1)*6


GRU=min(range(1,RC+1),key=lambda h:abs(count(h,"gru")-count(RC,"rc")))
READERS=("rc","gru")
OWN={"slots":"rc","tied":"gru"}


def contacts(logits,soft=False):
    """Four competing levels and twelve independent contacts on every tick."""
    local,kind=logits.split([12,4],-1)
    if soft:return torch.cat([local.sigmoid(),kind.softmax(-1)],-1)
    top=F.one_hot(kind.argmax(-1),4)
    return torch.cat([(local>=0).to(logits),top.to(logits)],-1)


class Reader(nn.Module):
    def __init__(self,i,arm):
        super().__init__()
        assert arm in READERS and i in (1,2,3)
        torch.manual_seed(813117+i)
        self.arm=arm
        self.width=h=RC if arm=="rc"else GRU
        self.cell=nn.Linear(EYE+h,2*h)if arm=="rc"else nn.GRUCell(EYE,h)
        self.output=nn.Linear(h,6)
        self.n=sum(p.numel()for p in self.parameters())
        assert self.n==count(h,arm)

    def sense(self,x):
        word=torch.where(x<=6,(x>0).long(),x-5)
        current=F.one_hot(word,d.ALPHABET+1)[...,1:].float()
        who=(x[...,None]==torch.arange(1,7,device=x.device))
        return torch.cat([current.unsqueeze(2).expand(-1,-1,6,-1),who[...,None].float()],-1)

    def flow(self,x,start=None):
        u=self.sense(x)
        t,b=x.shape
        h=u.new_zeros((b*6,self.width))if start is None else start.reshape(b*6,self.width)
        hist=[]
        for q in u.reshape(t,b*6,EYE).unbind():
            if self.arm=="rc":
                k,v=self.cell(torch.cat([q,h],-1)).chunk(2,-1)
                h=h+k.sigmoid()*(v.tanh()-h)
            else:h=self.cell(q,h)
            hist.append(h)
        state=torch.stack(hist).view(t,b,6,self.width)
        z=self.output(state)
        return torch.cat([z[...,0],z[...,1],z[...,2:].mean(-2)],-1),state.flatten(2)


def step(reader,relay,word,state=None,soft=False):
    """Word only. Same transition used by the causal bulk scan in exam."""
    a,b=(None,None) if state is None else state.split([6*reader.width,relay.width],-1)
    z,h=reader.flow(word[None],a)
    out,s=relay.flow(contacts(z,soft),b)
    return out[0],torch.cat((h[0],s[0]),-1)


def objective(z,y):
    kind=F.cross_entropy(z[...,12:].flatten(0,1),y[...,12:].argmax(-1).flatten(),
                         reduction="none").reshape(z.shape[:2])
    loss=kind+2*F.binary_cross_entropy_with_logits(z[...,:12],y[...,:12],reduction="none").mean(-1)
    dot=y[...,15]==0
    return (loss[dot].mean()+loss[~dot].mean())*.5
