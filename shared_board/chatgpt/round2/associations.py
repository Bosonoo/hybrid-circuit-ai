"""H1. Feedback through generic, distributed, rapidly adapting connections."""
import math
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from lessons import W,L
from pulse import D,RETURN,Charge,Recurrent

WIDTH = 128
STEPS = 12


class Links(NamedTuple):
    metric: torch.Tensor
    coupling: torch.Tensor


class Routes(NamedTuple):
    voice: torch.Tensor
    signal: torch.Tensor
    amount: torch.Tensor
    links: Links


def advance(key,value,amount,links):
    """One recursive least-squares step, shared by C and G.

    P starts at I and M at zero. For each message reduce interference
    along one distributed direction. Neither direction is assigned to
    an item. At no time is a past list of queries or tokens needed.
    """
    p,m = links
    projected = p @ key[:,:,None]
    scale = (projected*key[:,:,None]).sum(1)
    gain = (amount/(.025+amount*scale))[:,:,None]
    error = value[:,None] - key[:,None] @ m
    return Links(p-(gain*projected) @ projected.transpose(1,2), m+(gain*projected) @ error)


def steps(k,v,g,links):
    # Read the incoming links. The update becomes visible on the next
    # message. Keep earlier tensors only while training a sequence.
    if k.shape[1]==1:
        new = advance(k[:,0],v[:,0],g[:,0],links)
        return links,new
    changes = []
    for a,b,c in zip(k.unbind(1),v.unbind(1),g.unbind(1)):
        changes.append(links)
        links = advance(a,b,c,links)
    return Links(*(torch.stack(a,1).flatten(0,1) for a in zip(*changes))),links


def projection(seed):
    # Random positive/negative position x letter connections. The two
    # supplies are represented by their difference. Null symbols have
    # no drive. No word table or trained identifier embeddings.
    r = torch.Generator().manual_seed(seed+161199)
    x = torch.randn(W,L,WIDTH,generator=r)
    x[:,0] = 0.
    return x.flatten(0,1)


class Association(nn.Module):
    def __init__(self,arm,h,command,seed,widths):
        super().__init__()
        a,b,r,s = widths
        unit = Charge if arm=="C" else Recurrent
        self.local = unit(3*D+8,a,fast=True)
        self.attention = nn.Linear(a,5)
        self.control = unit(a+3*D+h,b,fast=True)
        self.modulation = nn.Linear(b,1)
        self.internal = unit(2*WIDTH+24,r,feedback=True,fast=True)
        self.aperture = nn.Linear(r,1)
        self.injection = unit(WIDTH+b+r,s,fast=True)
        self.output = nn.Linear(s,h+RETURN+command+1)
        self.parts = h+RETURN,command,1
        self.slope = nn.Parameter(torch.tensor(2.))
        self.offset = nn.Parameter(torch.tensor(0.45))
        self.register_buffer("lines",projection(seed))
        self.register_buffer("places",torch.arange(W)*L)
        with torch.no_grad():
            self.modulation.bias.fill_(-.5)
            self.output.bias[-1] = -.4
            self.aperture.bias.zero_()

    def start(self,n):
        return Links(torch.eye(WIDTH,device=self.lines.device).expand(n,-1,-1),
                     self.lines.new_zeros(n,WIDTH,WIDTH))

    def physical(self):
        return [v.physical() for v in (self.local,self.control,self.internal,self.injection)]

    def code(self,ids):
        # Fixed connections are independent of tokenisation and vocabulary.
        n,t,_ = ids.shape
        ix = (ids.long()+self.places).reshape(n*t,W)
        y = F.embedding_bag(ix,self.lines,mode="sum")
        return F.normalize((.65*y).tanh(),dim=-1).reshape(n,t,WIDTH)

    def receive(self,x,q,pos,hidden,params):
        valid = q[...,0].ne(0)
        gap = torch.zeros_like(x[:,:1])
        src = torch.cat((torch.cat((gap,x[:,:-1]),1),x,torch.cat((x[:,1:],gap),1),
                         pos.tanh()[None].expand(len(q),-1,-1)),-1)
        signals = self.local(src,params=params[0])[0]
        logits = self.attention(signals).transpose(1,2)
        # Soft order prior, mirrored for the first two heads.
        rank = torch.arange(q.shape[1],device=x.device,dtype=x.dtype)
        order = x.new_tensor([-.29,.29,0.,0.,0.])[:,None]*rank[None,:]
        attention = (logits*1.6+order[None]).masked_fill(~valid[:,None],-1e4).softmax(-1)
        words = self.code(q[...,2:])
        a,b = F.normalize(attention[:,:2] @ words,dim=-1,eps=.05).unbind(1)
        retained = (attention[:,2:] @ x).flatten(1)
        avg = (signals*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        src = torch.cat((avg,retained,.30*hidden),1)
        ctrl = self.control(src[:,None].expand(-1,2,-1).contiguous(),params=params[1])[0][:,-1]
        g = (2.5*self.modulation(ctrl)).sigmoid()
        return a,b,g,ctrl

    def settle(self,z,memory,params,ticks):
        # The same update at every tick. The previous reading supplies
        # its own next input. No end marker, branch id or clock input.
        p,m = memory
        state = None
        scale = math.sqrt(WIDTH)
        slope = self.slope.clamp(0.,3.3).exp()
        for _ in range(ticks):
            use = z[:,None]
            candidate = (use @ m).squeeze(1)
            occupied = 1.-((use @ p).squeeze(1)*z).sum(1,keepdim=True)
            size = candidate.norm(dim=1,keepdim=True)
            gate = torch.cat(((z*scale).tanh(),(candidate*scale).tanh(),
                              (2*occupied-1).expand(-1,12).tanh(),(2*size-1).expand(-1,12).tanh()),1)
            pulses,state = self.internal(gate[:,None],state,params[2])
            openness = (slope*(occupied-self.offset)+self.aperture(pulses[:,0])).sigmoid()
            z = F.normalize(torch.lerp(z,candidate,openness),dim=-1,eps=.05)
        return (z*scale).tanh(),pulses[:,0]

    def forward(self,x,q,pos,h,previous=None,params=None,ticks=STEPS):
        if params is None:
            params = self.physical()
        if previous is None:
            previous = self.start(len(q))
        batch,t = q.shape[:2]
        a,b,g,ctrl = self.receive(x.flatten(0,1),q.flatten(0,1),pos,h,params)
        series,final = steps(*(v.reshape(batch,t,-1) for v in (a,b,g)),previous)
        z,y = self.settle(a,series,params,ticks)
        src = torch.cat((z,ctrl,y),1)
        u = self.injection(src[:,None].expand(-1,2,-1).contiguous(),params=params[3])[0][:,-1]
        voice,move,gate = self.output(u).split(self.parts,1)
        return Routes(voice.tanh(),move.tanh(),(2.*gate).sigmoid(),final)


def widths(arm,h,z):
    if arm=="C":
        return 80,112,48,144
    # Same learned maps and analog interface. Solve for active widths,
    # counting both GRU bias vectors and all input and output wires.
    from joint import ZH
    def count(typ,h,z,a,b,r,s):
        fields = [(3*D+8,a),(a+3*D+h,b),(2*WIDTH+24,r),(WIDTH+b+r,s)]
        total = 2+5*(a+1)+(b+1)+(r+1)+(s+1)*(h+RETURN+z+1)
        if typ=="C":
            return total+sum((3*(x+(y if j==2 else 0))+4)*y for j,(x,y) in enumerate(fields))
        return total+sum(3*(x+y+2)*y for x,y in fields)
    target = count("C",192,ZH["C"],80,112,48,144)
    options = [(a,b,r,s) for a in range(56,81,4) for b in range(84,109,4)
               for r in range(40,53,4) for s in range(104,141,2)]
    def score(w):
        gap = abs(count("G",h,z,*w)/target-1.)
        return round(gap,3),sum((a/b-1.)**2 for a,b in zip(w,(68,96,48,120)))
    return min(options,key=score)
