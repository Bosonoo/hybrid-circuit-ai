"""WHETSTONE. The writer's own proposed interpretation meets its next-piece currents.

All original spellings, including vocabulary outside practice, remain possible.
No teacher projection, names, lexer, assigned facts or desired actions are read.
"""
from pathlib import Path
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreshadow_cell import D

ARMS=("live","hold","mixed")
RANK=192
LIMIT=10.
SEED=6129317


class Contact(nn.Module):
    def __init__(self,cols):
        super().__init__()
        self.register_buffer("cols",cols.clone().long())
        n=len(cols)
        assert cols.ndim==1 and 32<n<4096 and cols[0]==3 and cols[1]>=8
        assert (cols[1:]>cols[:-1]).all()and cols[-1]<4096
        self.ear=nn.Linear(n+1,RANK)
        self.what=nn.Linear(D,RANK,bias=False)
        self.speak=nn.Linear(RANK,n,bias=False)
        nn.init.zeros_(self.speak.weight)
        self.params=(n*2+2+D)*RANK
        assert self.params==sum(t.numel()for t in self.parameters())

    def forward(self,sense,voltage):
        x=self.ear(sense).tanh()
        y=self.what(voltage).tanh()
        return LIMIT*torch.tanh(self.speak(x*y)/LIMIT)

    def feature(self,raw,onset):
        p=raw.float().softmax(-1).index_select(-1,self.cols)
        return torch.cat((p.sqrt(),onset.float().unsqueeze(-1)),-1)

    def apply_to(self,raw,onset,voltage):
        delta=self(self.feature(raw,onset),voltage)
        addition=torch.zeros_like(raw).index_copy_(-1,self.cols,delta)
        return raw+addition


def make(i,cols,device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED+i)
        return Contact(cols.cpu()).to(device)


class Writer(nn.Module):
    def __init__(self,writer,arm,contact):
        super().__init__()
        assert arm in (*ARMS,"old") and writer.arm=="forecast"
        self.writer=writer
        self.arm=arm
        self.interaction=contact

    def initial(self,n):
        tail=self.writer.initial(n)
        zero=torch.zeros_like(tail[-1][-1])
        return ((zero,),)+tail

    def evidence(self,tail):
        return tail[0][0] if self.arm=="hold"else tail[-1][-1]

    def stage(self,token,past):
        assert token.ndim==2 and token.size(1)==1
        scores,carry,proposal=self.writer.stage(token,past[1:])
        first=token.eq(2)
        held=torch.where(first,proposal[:,0],past[0][0]).masked_fill(token.eq(0),0.)
        state=((held,),)+carry
        return scores[:,0],state

    def read(self,raw,token,selected):
        return self.interaction.apply_to(raw,token[:,0].eq(2),selected)

    def forward(self,token,past):
        scores,tail=self.stage(token,past)
        return self.read(scores,token,self.evidence(tail))[:,None],tail
