"""One selective rule on terminal writes. Generation remains entirely free."""
import torch
from ligature_cell import Ligature,exchange

NATIVE=("full","select","lag","never","turned")
CHOICES=(*NATIVE,"swap")


def gates(rule,prior,symbol,join):
    if rule not in NATIVE:
        raise ValueError(rule)
    bank,prefix,marks=prior
    active=prefix.square().sum(1,keepdim=True)>.5
    continuing=active&join[symbol,None]
    finish=active&~continuing
    many=marks[:,1:2]>.5
    former=marks[:,2:3]>.5
    if rule=="lag":
        allow=former
    elif rule=="full":
        allow=torch.ones_like(many)
    elif rule=="never":
        allow=torch.zeros_like(many)
    else:
        allow=many
    carry=torch.where(finish,many,former)&(symbol[:,None]!=0)
    refuse=finish&~allow&(marks[:,:1]==1)&(symbol[:,None]!=0)
    return continuing,carry,refuse


class Selective(Ligature):
    def __init__(self,body,codec):
        super().__init__(body,codec)
        self.choose("full")

    def choose(self,rule):
        if rule not in CHOICES:
            raise ValueError(rule)
        self.rule="select" if rule=="swap" else rule
        self.mode="wrong" if rule=="turned" else "prefix"

    def silent(self,n):
        bank,word,role=super().silent(n)
        return bank,word,role.new_zeros(n,3)

    def tick(self,symbol,prior):
        bank,word,marks=prior
        live,carry,refuse=gates(self.rule,prior,symbol,self.join)
        light,(candidate,prefix,role)=super().tick(symbol,(bank,word,marks[:,:1]))
        # A suppressed update is always on an incoming user transition.
        # Output on that transition is unchanged (there is no answer contact).
        next_bank=torch.where(refuse,bank,candidate)
        return light,(next_bank,prefix,torch.cat((role,live.float(),carry.float()),1))
