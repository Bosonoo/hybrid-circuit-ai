"""One additional conductance field on the original free writer.

Letter currents use the visible line and the frozen embedding of the writer.
Pages carry a distinct sensory tag. They cannot open the owner's old write line.
"""
from typing import NamedTuple
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from wholeword_cell import (Region,STEPS,INNER,FEATURE,CHANNELS,VALUE,BODY,
                            GAIN,Packed,signs)
from book_cell import norm


def wires(values,counts):
    # Same word adjacencies as WHOLEWORD. A 288-light view can have up to
    # 144 separate alphabetic sites, with no adjacency across a line.
    width=max(int(counts.max()),1)
    assert 1<=width<=144
    mask=torch.arange(width)<counts[...,None]
    sample,line,at=mask.nonzero(as_tuple=True)
    ix=torch.arange(len(at))
    assert len(values)==len(at)
    return Packed(values,sample,line,at,torch.where(at>0,ix-1,-1),
                  torch.where(at+1<counts[sample,line],ix+1,-1),mask)


def packet(lines):
    counts=torch.tensor([[len(x) for x in row] for row in lines])
    return wires(torch.cat([x for row in lines for x in row],0),counts)


def encode(s):
    return np.frombuffer(s.encode("ascii"),np.uint8).astype(np.int16)-32


class Light:
    def __init__(self,writer,port):
        self.port=port
        self.words=norm(writer.body.embedding.weight.detach().float())[:,:BODY].contiguous()
        self.abc=signs()

    def letters(self,unit):
        ids=[*self.port.encode(unit),3]
        a=torch.zeros(STEPS,dtype=torch.long)
        a[:min(len(ids),STEPS)]=torch.tensor(ids[:STEPS])
        return a

    def line(self,raw,page):
        # No transcript lookup, spelling lexicon or object dictionary.
        assert raw.ndim==1 and len(raw)<=288 and (not len(raw) or (raw.min()>=0 and raw.max()<=94))
        data=(raw+32).astype(np.uint8).tobytes()
        runs=list(re.finditer(rb"[A-Za-z]+",data))
        if not runs:
            return self.words.new_empty(0,FEATURE)
        ids=[]
        flags=[]
        for m in runs:
            a,b=m.span()
            ids.append(self.letters(raw[a:b]))
            flags.append([65<=data[a]<=90,min(16,b-a)/16.,
                        b<len(data) and data[b] in b".!?",b<len(data) and data[b]==44])
        token=torch.stack(ids)
        last=(token!=0).sum(-1)-1
        k=torch.where(token[torch.arange(len(last)),last]==3,last-1,last)
        active=torch.cat((self.words[token[:,0]],self.words[token[torch.arange(len(token)),k]]),-1)
        active[:,0]=1. if page else -1.
        z=self.abc[token]*token.ne(0).unsqueeze(-1)
        return torch.cat((active,torch.tensor(flags),z.flatten(1)),1)


class Chamber(NamedTuple):
    bank:torch.Tensor
    word:torch.Tensor
    use:torch.Tensor
    stop:torch.Tensor
    page:bool


class Leaf(Region):
    def __init__(self):
        super().__init__("protect")
        self.stop=nn.Linear(2*INNER,1)
        nn.init.zeros_(self.speak.weight)
        nn.init.zeros_(self.speak.bias)

    def update(self,bank,x):
        field,keep,change=self.exchange(x)
        for k in range(field.shape[1]):
            result=self.integrate(field[:,k],keep[:,k],change[:,k],bank)
            bank=result.bank
        return result,self.stop(field[:,-1]).squeeze(-1)

    def sense(self,state,x,page=False):
        # For evaluation consume one line at a time. A missing page has
        # no event at all. An empty one is sensed and deposits no word.
        start=self.initial(1) if state is None else state.bank
        res,end=self.update(start,packet([[x]]))
        return Chamber(res.bank,res.active,res.gate,end,bool(page or (state and state.page)))

    def return_current(self,s):
        z=GAIN*F.linear(s.word,self.alphabet)
        # The probability of still spelling falls at the first end contact.
        finish=z.softmax(-1)[...,3]
        alive=torch.cat((torch.ones_like(finish[:,:1]),(1.-finish).cumprod(1)[:,:-1]),1)
        gate=(2*s.use.sigmoid()-1.).clamp(0.,1.)
        share=alive*gate[:,None]*(1.-finish*(1.-s.stop.sigmoid()[:,None]))
        return z[0],share[0] if s.page else torch.zeros_like(share[0])

    @staticmethod
    def combine(ordinary,current,tick):
        z,g=current
        if tick>=STEPS or g[tick]<=0:
            return ordinary
        mix=g[tick]
        return torch.logaddexp(ordinary.log_softmax(-1)+torch.log1p(-mix),
                                z[tick].log_softmax(-1)+mix.log())


class WriterState(NamedTuple):
    parent:tuple
    field:Chamber
    rng:torch.Tensor
