"""DW1. One persistent event state, one charge model and a matched GRU control."""
from pathlib import Path
from typing import NamedTuple
import sys
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse import Charge,Recurrent
from world_units import Q,A,V,NAMES

EMBED = 80
WIDTH = 192
READERS = 3
KEYS = 48
EACH = 80
MEMORY = READERS*EACH
LINES = 256
CLOCK = 48
OUT = 224
CODES = {"C":160,"G":121}


class State(NamedTuple):
    cells: torch.Tensor
    links: torch.Tensor


def cell(net,external,initial,parameters):
    if isinstance(net,Charge):
        x = (initial*parameters[3]).tanh()
        keep,bias = net.affine(torch.cat((external,x),1),parameters)
        v = keep*initial+bias
        return (v*parameters[3]).tanh(),v
    group = net.gru
    i,j,k = F.linear(external,group.weight_ih_l0,group.bias_ih_l0).chunk(3,1)
    r,z,t = F.linear(initial,group.weight_hh_l0,group.bias_hh_l0).chunk(3,1)
    aim = (k+(i+r).sigmoid()*t).tanh()
    v = torch.lerp(aim,initial,(j+z).sigmoid())
    return v,v


class Mixed(nn.Module):
    """All names, conversations and drawings use this one transition.

    The output population runs from rest for each reply and does not
    inform the next message. No sequence of previous replies is needed.
    """
    def __init__(self,family,seed):
        super().__init__()
        assert family+str(seed) in NAMES
        torch.manual_seed(537513+seed)
        self.family = family
        block = Charge if family=="C" else Recurrent
        local = CODES[family]
        self.sense = nn.Embedding(V,EMBED,padding_idx=0)
        self.parts = block(3*EMBED,local,fast=True)
        self.combine = nn.Linear(2*local+EMBED,WIDTH)
        self.drain = nn.Linear(WIDTH,2)
        self.think = block(WIDTH,WIDTH,feedback=True,fast=True)
        self.control = nn.Linear(2*WIDTH,READERS*(KEYS+1)+2*MEMORY)
        self.reverse = nn.Linear(MEMORY,MEMORY,bias=False)
        self.returned = nn.Linear(MEMORY,MEMORY,bias=False)
        self.cross = nn.Linear(MEMORY,MEMORY,bias=False)
        self.message = nn.Linear(2*WIDTH+MEMORY,LINES)
        self.clock = nn.Parameter(torch.randn(A,CLOCK)*.65)
        self.speak = block(LINES+CLOCK,OUT,feedback=True,fast=True)
        self.emit = nn.Linear(OUT,V)

    def rest(self,n):
        return State(self.clock.new_zeros(n,WIDTH),self.clock.new_zeros(n,READERS,KEYS,EACH))

    def physical(self):
        return self.parts.physical(),self.think.physical(),self.speak.physical()

    def hear(self,x,params):
        b,t,j = x.shape
        ids = x.reshape(b*t,j)
        gate = ids.ne(0)
        length = gate.sum(1).clamp_min(1)
        source = self.sense(ids).tanh()
        # All words of this one line, never the words of a later line.
        context = F.pad(source,(0,0,1,1))
        signals = torch.cat([context[:,i:i+j] for i in range(3)],-1)
        y = self.parts(signals,params=params)[0]
        last = y.gather(1,(length-1)[:,None,None].expand(-1,1,y.shape[-1])).squeeze(1)
        total = (torch.cat((y,source),-1)*gate[...,None]).sum(1)/length.float().sqrt()[:,None]
        return self.combine(torch.cat((total,last),-1)).tanh().view(b,t,WIDTH)

    def listen(self,x,state=None,params=None,cut=""):
        # Padding below belongs only to the vectorized calculation.
        b,t,j = x.shape
        if state is None:
            state = self.rest(b)
        p = self.physical() if params is None else params
        assert cut in ("","cells","links","both") and j==Q
        active = x[:,:,0].ne(0)[:,:,None]
        line = self.hear(x,p[0])
        f = (4.+2.*self.drain(line)).sigmoid()
        v,matrix = state
        voltages = []
        for i in range(t):
            src = v if cut not in ("cells","both") else torch.zeros_like(v)
            y,z = cell(self.think,line[:,i],src*f[:,i,:1],p[1])
            voltages.append(y)
            v = torch.where(active[:,i],z,v)
        joined = torch.cat((line,torch.stack(voltages,1)),-1)
        key,rate,word,mod = self.control(joined).split((READERS*KEYS,READERS,MEMORY,MEMORY),2)
        key = F.normalize(key.reshape(b,t,READERS,1,KEYS),dim=-1,eps=.05)
        rate = (2.*rate-1.).sigmoid()[:,:,:,None,None]
        mod = mod.tanh()
        answers = []
        for i in range(t):
            k = key[:,i]
            src = matrix if cut not in ("links","both") else torch.zeros_like(matrix)
            old = src*f[:,i,1,None,None,None]
            before = k @ old
            a = before.flatten(1)
            # The same transient links can register a new claim or a
            # change of an old claim. Neither case has an input bit.
            routed = self.returned(a).tanh()*mod[:,i]
            aim = (word[:,i]+self.reverse(a)+self.cross(routed)).tanh().view_as(before)
            update = rate[:,i]*(aim-before)
            after = old+k.transpose(2,3) @ update
            matrix = torch.where(active[:,i,:,None,None],after,matrix)
            answers.append((k @ after).flatten(1))
        drive = self.message(torch.cat((joined,torch.stack(answers,1)),-1)).tanh()
        return drive,State(v,matrix)

    def reply(self,drive,p=None):
        # No per-symbol input other than the fixed clock and constant drive.
        sig = drive.flatten(0,1)
        e = sig[:,None].expand(-1,A,-1)
        clock = self.clock.tanh()[None].expand(len(sig),-1,-1)
        x = torch.cat((e,clock),2)
        y = self.speak(x,params=p)[0]
        return self.emit(y).view(*drive.shape[:2],A,V)

    def forward(self,x,state=None,params=None,cut=""):
        p = self.physical() if params is None else params
        drive,s = self.listen(x,state,p,cut)
        return self.reply(drive,p[2]),s


def size(net):
    assert all(p.requires_grad for p in net.parameters())
    return sum(p.numel() for p in net.parameters())


def make(n):
    assert n in NAMES
    return Mixed(n[0],int(n[1]))
