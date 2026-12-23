"""WISHBONE. Bounded per-post state inside a writer. No event or instruction labels."""
from typing import NamedTuple
import torch
from torch import nn
from penrest_cell import Onset

ARMS=("carry","renew","bag","gru")
N=131
D=128


class Live(NamedTuple):
    bank:torch.Tensor
    level:torch.Tensor
    proposed:torch.Tensor


class View(NamedTuple):
    state:Live
    rule:torch.Tensor
    answer:torch.Tensor
    prediction:torch.Tensor
    revise:torch.Tensor


class Intent(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.local=Onset(arm if arm in ("gru","bag")else"rc")
        self.incoming=nn.Linear(3*N,D,bias=False)
        self.proposal=nn.Linear(D+32,D)
        self.change=nn.Linear(D+32,D)
        self.read=nn.Linear(D,3*N,bias=False)
        self.sound=nn.Linear(D+33,3)
        # No transmission of the new state before fitting.
        for w in (self.read,self.sound):
            nn.init.zeros_(w.weight)
            if w.bias is not None:nn.init.zeros_(w.bias)

    def begin(self,n):
        z=self.sound.weight.new_zeros
        return Live(z(n,3*N),z(n,1),z(n,D))

    def receive(self,local,reading,previous):
        memory,active,old=previous
        rule=self.local.out(local)
        stay,admit,clear=rule.softmax(1).split(1,1)
        bank=memory*stay+reading.flatten(1)*admit
        level=active*stay+admit
        # Both versions charge the same prior evidence and use the same
        # size and cost. Only one returns last turn's proposed intention.
        rebuilt=self.incoming(memory).tanh()
        prior=rebuilt if self.arm=="renew"else old
        inp=torch.cat((local,prior),1)
        permission=self.change(inp).sigmoid()
        candidate=(self.proposal(inp)+self.incoming(bank)).tanh()
        proposal=prior+permission*(candidate-prior)
        now=Live(bank,level,proposal)
        answer=self.sound(torch.cat((local,proposal,level),1))
        prediction=(9.*bank+self.read(proposal)).reshape(-1,3,N)
        return View(now,rule,answer,prediction,permission)

    def tick(self,ids,reading,previous):
        return self.receive(self.local.layer(ids,True),reading,previous)


def make(seed,arm):
    torch.manual_seed(5713943+seed)
    return Intent(arm)
