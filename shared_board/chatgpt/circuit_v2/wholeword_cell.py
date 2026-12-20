"""WHOLEWORD. An electrical spelling region on the frozen language transition.

A completed owner utterance is available when its end marker arrives. A reply
steps one ordinary language contact at a time. No information from another
utterance or another example may appear in a query or a value.
"""
import re
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from book_cell import norm
from refrain_cell import Refrain
from typecase_cell import last_voltage
from wholeword_cases import VARIANTS

ROWS=32
STEPS=12
CHANNELS=16
VALUE=STEPS*CHANNELS
BODY=64
FLAGS=4
FEATURE=2*BODY+VALUE+FLAGS
INNER=48
LOOPS=4
VOCAB=4096
TURNS=4
GAIN=4.
SITES=56


def signs():
    # Twelve data bits. Four parity contacts distinguish close vocabulary
    # indices without an output restricted to the observed words.
    cols=torch.arange(VOCAB)[:,None].bitwise_right_shift(torch.arange(12)).bitwise_and(1)
    extra=cols.reshape(-1,3,4).sum(1).remainder(2)
    return torch.cat((cols,extra),1).float().mul(2.).sub(1.)


def words(port,currents):
    """Alphabet transducer. No speaker meaning or requested role in this operation."""
    assert currents.ndim==1 and currents.min()>=0 and currents.max()<=94
    tokens=list(map(int,port.encode(currents)))
    ends=np.cumsum([len(port.output[t]) for t in tokens])
    raw=bytes((currents+32).astype(np.uint8))
    assert raw==b"".join(bytes((port.output[t]+32).astype(np.uint8)) for t in tokens)
    units=list(re.finditer(rb"[A-Za-z]+",raw))
    if not 0<len(units)<=SITES:
        raise ValueError("unsupported word count")
    points=[]
    signs_in=torch.zeros(len(units),STEPS,dtype=torch.long)
    aux=torch.zeros(len(units),FLAGS)
    for j,m in enumerate(units):
        a,b=m.span()
        inner=list(port.encode(currents[a:b]))
        points.append(int(np.searchsorted(ends,b)))
        # Overlong strings have no completion mark. No truncation is
        # accepted for any required target by the examiner.
        parts=(inner+[3])[:STEPS]
        signs_in[j,:len(parts)]=torch.tensor(parts)
        aux[j]=torch.tensor([float(65<=raw[a]<=90),min(16,b-a)/16.,
                   float(b<len(raw) and raw[b] in b".!?"),float(b<len(raw) and raw[b]==44)])
    return tokens,points,signs_in,aux


def contacts(body,symbols,old):
    # Preserve the earlier speaker's lexical return as well as the cascade.
    # Refrain.sense alone omits its separate last-layer output current.
    if isinstance(body,Refrain):
        h,s,light=body.circuit(symbols,old)
        same,twin=torch.tanh(body.intensity(h).float()).chunk(2,-1)
        delta=F.linear(torch.cat((same*light,twin*light),-1),body.both)*(18./body.echo_width)
        logits=F.linear(h,body.embedding.weight)+delta
    else:
        h,s=last_voltage(body,symbols,old)
        logits=F.linear(h,body.embedding.weight)
    spectral=torch.cat((norm(body.embedding(symbols))[...,:BODY],norm(h)[...,:BODY]),-1)
    return logits[:,-1].contiguous(),s,spectral


def levels(currents,indices,codes,flags,alphabet):
    selected=currents[indices]
    write=alphabet[codes]*codes.ne(0).unsqueeze(-1)
    return torch.cat((selected,flags,write.flatten(1)),1)


class Packed(NamedTuple):
    features:torch.Tensor
    sample:torch.Tensor
    turn:torch.Tensor
    place:torch.Tensor
    prev:torch.Tensor
    next_:torch.Tensor
    mask:torch.Tensor


def pack(features,counts):
    """Only practice tape samples are packed. Topology stops at every line break."""
    n,t=counts.shape
    width=int(counts.max())
    assert t<=TURNS and width<=SITES and width>=1 and (counts[:,-1]>0).all()
    valid=torch.arange(width)<counts.unsqueeze(-1)
    sample,turn,place=valid.nonzero(as_tuple=True)
    idx=torch.arange(len(place))
    prev=torch.where(place>0,idx-1,-1)
    next_=torch.where(place+1<counts[sample,turn],idx+1,-1)
    assert len(place)==len(features)
    return Packed(features,sample,turn,place,prev,next_,valid)


class Stream(NamedTuple):
    parent:tuple
    bank:torch.Tensor
    active:torch.Tensor
    opening:torch.Tensor
    phase:torch.Tensor


class Summary(NamedTuple):
    bank:torch.Tensor
    address:torch.Tensor
    gate:torch.Tensor
    active:torch.Tensor
    keep:torch.Tensor


class Region(nn.Module):
    def __init__(self,variant):
        super().__init__()
        assert variant in VARIANTS
        self.variant=variant
        self.lift=nn.Linear(FEATURE,INNER)
        self.adjacent=nn.Linear(3*INNER,2*INNER)
        self.write=nn.Linear(INNER,ROWS)
        self.permit=nn.Linear(2*INNER,ROWS)
        self.ask=nn.Linear(2*INNER,ROWS)
        self.speak=nn.Linear(2*INNER,1)
        self.register_buffer("alphabet",signs(),persistent=False)

    def initial(self,n):
        return self.lift.weight.new_zeros(n,ROWS,VALUE)

    def exchange(self,x):
        # Compute the independent per-line proposals together. This function
        # accesses no prior word bank. Recurrence between turns is below.
        start=self.lift(x.features)
        h=start.tanh()
        for _ in range(LOOPS):
            neighbours=F.pad(h,(0,0,0,1))
            drive,level=self.adjacent(torch.cat((neighbours[x.prev],h,neighbours[x.next_]),-1)).chunk(2,-1)
            h=h+level.sigmoid()*((start+drive).tanh()-h)
        index=x.sample,x.turn,x.place
        p=x.mask
        a=h.new_zeros((*p.shape,INNER))
        a[index]=h
        field=torch.cat((a.sum(2)/p.sum(2,keepdim=True).clamp_min(1),
                         a.masked_fill(~p[...,None],-1.).amax(2)),dim=-1)
        local=self.write(a)-3.
        gate=self.permit(field)
        if self.variant=="local":
            local=local+gate.unsqueeze(-2)
        score=local.masked_fill(~p[...,None],-torch.inf)
        part=F.pad(score,(0,0,1,0)).softmax(2)[:,:,1:]
        if self.variant=="protect":
            part=part*gate.sigmoid().unsqueeze(-2)
        # Weighted sum over complete word sites in the current utterance.
        values=h.new_zeros((*p.shape,VALUE))
        values[index]=x.features[:,-VALUE:]
        amount=part.transpose(2,3)@values
        carry=(1.-part.sum(2)).clamp(0.,1.)
        return field,carry,amount

    def integrate(self,field,keep,change,bank):
        nxt=bank*keep.unsqueeze(-1)+change
        q=self.ask(field).softmax(-1)
        held=torch.bmm(q.unsqueeze(1),nxt).reshape(-1,STEPS,CHANNELS)
        return Summary(nxt,q,self.speak(field).squeeze(-1),held,keep)

    def forward(self,x):
        field,keep,deposit=self.exchange(x)
        bank=self.initial(len(field))
        for k in range(field.shape[1]):
            res=self.integrate(field[:,k],keep[:,k],deposit[:,k],bank)
            bank=res.bank
        return res

    def receive(self,pulse,previous,view="live"):
        # Called on a complete printed or direct owner turn. Only earlier
        # stored charges move in diagnostic interventions.
        field,hold,delta=self.exchange(pulse)
        assert field.shape[1]==1
        prior=previous
        if view=="swap":
            prior=previous[torch.arange(len(previous))^1]
        elif view=="erase":
            prior=torch.zeros_like(previous)
        elif view=="sham":
            prior=previous.clone()
        elif view!="live":
            raise ValueError(view)
        return self.integrate(field[:,0],hold[:,0],delta[:,0],prior)

    def logits(self,ordinary,state):
        # No list of allowed answers. Every contact gets an ordinary score
        # and a signed read score. Limit the latter to the first twelve steps.
        phase=state.phase
        v=state.active[torch.arange(len(ordinary)),phase.clamp_max(STEPS-1)]
        reading=GAIN*F.linear(v,self.alphabet)
        g=state.opening[:,None]
        fused=torch.logaddexp(ordinary.log_softmax(-1)+F.logsigmoid(-g),
                            reading.log_softmax(-1)+F.logsigmoid(g))
        return torch.where((phase<STEPS)[:,None],fused,ordinary.log_softmax(-1))

    def step(self,body,chosen,state):
        values,parent=body(chosen[:,None],state.parent)
        now=state._replace(parent=parent,phase=(state.phase+1).clamp_max(STEPS))
        return values[:,0],now


def sensor(body,port,alphabet,views,before=None,last=False):
    # Unequal length turns are permitted at a fresh start. Later batched
    # turns must be bucketed by length to avoid resetting a living history.
    pieces=[words(port,v) for v in views]
    inputs=[([0] if before is None else [])+[1,*a,3]+([2] if last else []) for a,_,_,_ in pieces]
    n=len(pieces)
    width=max(map(len,inputs))
    if before is not None and any(len(x)!=width for x in inputs):
        raise ValueError("unbucketed continuation")
    data=torch.tensor([[0]*(width-len(x))+x for x in inputs])
    old=body.initial(n) if before is None else before.parent
    logits,parent,currents=contacts(body,data,old)
    rows=[]
    for j,(a,ends,codes,aux) in enumerate(pieces):
        offset=width-len(a)-1-int(last)
        rows.append(levels(currents[j],np.asarray(ends)+offset,codes,aux,alphabet))
    packed=pack(torch.cat(rows,0),torch.tensor([[len(v)] for v in rows]))
    return logits,parent,packed


def hear(body,region,port,views,state=None,last=False,view="live"):
    # A role delimiter is supplied by the direct language port. No truth,
    # role target, case ID, answer prefix or future input can enter here.
    head,p,s=sensor(body,port,region.alphabet,views,state,last)
    r=region.receive(s,region.initial(len(views)) if state is None else state.bank,view)
    stream=Stream(p,r.bank,r.active,r.gate,torch.zeros(len(views),dtype=torch.long))
    return head,stream
