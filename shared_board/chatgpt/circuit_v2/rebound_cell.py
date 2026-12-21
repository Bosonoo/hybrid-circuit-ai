"""REBOUND. A single bounded return on the electrical spelling field, after inspection."""
from typing import NamedTuple
import torch
from torch import nn
from notepad_cell import FIELD,Memory,STEPS,CHANNELS
from surpriser_cell import PATHS,score_for,likelihood
from haven_cell import Haven

WIDTH=32
RANGE=2.5
SIZE=STEPS*CHANNELS


class Context(NamedTuple):
    before:torch.Tensor
    after:torch.Tensor
    recent:torch.Tensor


class Drive(NamedTuple):
    words:torch.Tensor
    belief:torch.Tensor
    prior:torch.Tensor
    image:torch.Tensor
    activity:torch.Tensor
    target:torch.Tensor


def forecast(change,history):
    # Expected signed current under the eight forecasts. No sampling
    # of future pieces or access to the comparator's answer.
    values=history[-1]
    m=Memory(*values[:-1])
    distribution,shape=change.at(m.recent)
    assert not bool(m.index.any()) and torch.equal(distribution,values[-1])
    pulse=m.read[:,:,None]+shape
    expected=(pulse*distribution.exp()[:,None,:,None]).sum(2)
    return expected,distribution,pulse


def context(change,previous,now):
    a=forecast(change,previous)[0]
    b,p,drives=forecast(change,now)
    return Context(a,b,now[-1][4]),p,drives


class Bounce(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ("difference","raw","second","shuffled")
        self.kind=kind
        self.contact=nn.Linear(FIELD+SIZE,WIDTH)
        self.back=nn.Linear(WIDTH,SIZE)
        nn.init.zeros_(self.back.weight)
        nn.init.zeros_(self.back.bias)

    def forward(self,signal):
        a,b,now=signal
        if self.kind=="second":
            value=b
        elif self.kind=="raw":
            value=a
        else:
            value=a-b
        x=torch.cat((now,(value/3.).tanh().flatten(1)),1)
        hidden=self.contact(x).tanh()
        return RANGE*self.back(hidden).tanh().reshape(len(x),STEPS,CHANNELS)


def correct(net,signals,state):
    # No proposal, store, timer, read position or contact path is exchanged.
    last=state[-1]
    z=net(signals)
    return state[:-1]+((last[0],last[1]+z,*last[2:]),)


class Rebound(Haven):
    def __init__(self,base,delta):
        super().__init__(base,base.decision,base.rule,base.selector)
        self.delta=delta

    def scan(self,raw,history,view):
        menu,now=super().scan(raw,history,view)
        if view and history and int(history[-1][3].item())==0:
            x=context(self.change,history,now)[0]
            now=correct(self.delta,x,now)
        return menu,now


def loss(change,net,table,index,substitute):
    target=table.target[index]
    active=target.ne(0)
    inputs=Context(table.prior[substitute],table.image[index],table.activity[index])
    move=net(inputs)
    current=table.words[index]+move[:,:,None]
    score=score_for(current,target,change.alphabet,change.patterns)
    prob=likelihood(table.belief[index],score,active,True)
    error=-((prob*active).sum(1)/active.sum(1)).mean()
    return error,move.detach()
