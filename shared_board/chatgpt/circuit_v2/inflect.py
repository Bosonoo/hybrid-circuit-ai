"""Rehearsed variants can excite a write only in the absence of an old onset."""
import torch
from torch import nn
from torch.nn import functional as F
import accord
import salute


K=salute.K
CELLS=accord.z.FEATURES
ADDED=K*(CELLS+1)+K*(K+1)


def separator(trace,symbol,valid):
    # On the per-line trace a valid separator has discharged the first
    # bank. Only another separator at that instant marks a visitor end.
    return (trace==0.).all(1)&(symbol[:,0]>.5)&valid


def clear(contact,reset):
    return torch.where(reset[:,None],0.,contact)


class Alternate(accord.Support):
    def __init__(self):
        super().__init__("all")
        self.correct=nn.Linear(CELLS,K)
        self.limits=nn.Parameter(torch.zeros(K,K+1))
        self.shift=0

    def forward(self,x):
        primary=super().forward(x)
        alternate=self.correct(x)
        peak,index=alternate.max(-1)
        rule=self.limits[index]
        distance=(alternate-rule[...,:K]).square().sum(-1)
        passed=(distance<=rule[...,K].square())&(peak>.45)
        incoming=torch.roll(alternate,self.shift,-1) if self.shift else alternate
        pulse=F.pad(incoming,(0,K))
        offer=(primary.amax(-1)<=.45)&passed
        return torch.where(offer[...,None],pulse,primary)


class Corrected(salute.Reply):
    def contact(self,key,now,valid):
        contacts,light,force=super().contact(key,now,valid)
        z=accord.z
        reset=separator(key[:,z.CUT:z.CUT+z.WIRES],now,valid)
        return clear(contacts,reset),light,force


class Inflect(salute.Salute):
    core_type=Corrected

    def __init__(self,seed):
        super().__init__(seed)
        self.core.onset=Alternate()
