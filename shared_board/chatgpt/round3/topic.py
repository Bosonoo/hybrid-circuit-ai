"""R3Y. Input conductances with one leaky topic carried across messages.

Inputs are current characters and the previous charge. A rendered stimulus
goes through the ordinary model input. No answer connection or fact store.
"""
from functools import lru_cache
from pathlib import Path
import re
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from timed_words import tokens, encode, Unit, ABC, HOME, OUT, checksum, save, size
from stream_cfb import ALPHABET

CODE="R3Y"
LEN=32
COPY=65
CHANNELS=66
TERM=16
TOPIC=24
BANDS=16
FEATS=9
WIDTHS=dict(C=48,G=31)


def codes(values):
    # A twelve-letter lowercase word fits in int64. Zero reserved for padding.
    digits=(values-1).clamp(min=0)
    digits=torch.where(digits>26,digits-26,digits)
    power=27**torch.arange(12,device=values.device)
    return (power*digits).sum(-1)


def receptor(value,known):
    digits=codes(value)
    pos=torch.searchsorted(known,digits)
    matched=digits==known[pos]
    return (pos+1)*matched


def words(text):
    return re.findall("[a-zA-Z]+",text)[:TERM]


def vocabulary(values):
    vocab=sorted({w.lower()[:12] for s in values for w in words(s)})
    x=tokens(encode(vocab,"cpu"))[:,0,:]
    keys=codes(x).sort().values
    assert keys.unique().numel()==len(vocab) and keys[0]>0
    return torch.cat([keys,torch.tensor([2**61])])


class Listen(nn.Module):
    def __init__(self,family,known):
        super().__init__()
        self.register_buffer("known",known)
        w=WIDTHS[family]
        self.term=nn.Embedding(len(known),BANDS,padding_idx=0)
        self.sense=Unit(family,3*BANDS+FEATS,w)
        self.emit=nn.Linear(w,3)
        self.salience=nn.Embedding(len(known),1,padding_idx=0)
        self.voltage=nn.Embedding(len(known),TOPIC,padding_idx=0)
        self.wave=nn.Linear(TOPIC*2,LEN*CHANNELS)
        with torch.no_grad():
            self.term.weight.mul_(.4)
            self.voltage.weight.mul_(.5)
            self.salience.weight.zero_()

    def encode(self,letters):
        rows=tokens(letters)
        valid=rows[:,:,0]!=0
        ids=receptor(rows,self.known)
        n=valid.sum(1,keepdim=True).clamp_min(1)
        i=torch.arange(TERM,device=rows.device)[None]
        first=i==0
        cap=(rows[:,:,0]>=ABC["A"])
        features=torch.stack((ids==0,cap,cap & ~first,first.expand_as(cap),i==n-1,
             i==n-2,(rows!=0).float().mean(-1),(i/n).clamp(max=1),
             (letters==ABC["?"]).any(1,keepdim=True).expand_as(cap)),-1).float()
        return rows,ids,features

    def listen(self,ids,features):
        ok=features[...,6]>0
        e=self.term(ids).tanh()
        padded=F.pad(e,(0,0,1,1))
        audio=torch.cat([padded[:,:-2],e,padded[:,2:],features],-1)
        v=self.emit(self.sense(audio))
        # One broad permission and a position contest with a null competitor.
        u,gate,pick=v.unbind(-1)
        a=u.masked_fill(~ok,-1.e4).softmax(-1)
        permit=(a*gate).sum(-1)
        pick=F.pad(pick.masked_fill(~ok,-1.e4),(0,1))
        # Sender and message type have different time scales. The message
        # type lasts one tick. Only the voltage from the senders survives.
        s=self.salience(ids).squeeze(-1)
        p=F.pad((6*s).masked_fill(ids==0,-1.e4),(0,1),value=2.).softmax(-1)[:,:-1]
        carrier=p*permit.sigmoid()[:,None]
        update=(carrier[...,None]*self.voltage(ids).tanh()).sum(-2)
        gain=carrier.sum(-1,keepdim=True)
        return permit,pick,gain,update

    def forward(self,ids,features,prior,t):
        permit,pick,gain,update=self.listen(ids,features)
        new=[]
        for g,u in zip(gain.view(-1,t,1).unbind(1),update.view(-1,t,TOPIC).unbind(1),strict=True):
            prior=prior*(1.-g)+u
            new.append(prior)
        z=torch.stack(new,1).flatten(0,1)
        # A common decoder receives a topic and analog presence of a value.
        # No role codes or output strings are stored in the inference path.
        p=pick.softmax(-1)[:,-1:]
        sound=self.wave(torch.cat(((1.-p)*z,p*z),-1)).view(-1,LEN,CHANNELS)
        return permit,pick,sound,prior

    def hear(self,letters,prior):
        rows,ids,features=self.encode(letters)
        active,pick,sound,nxt=self(ids,features,prior,1)
        return active,pick.argmax(-1),sound.argmax(-1),nxt


def render(raw,active,position,pattern):
    if active<=0:
        return raw
    terms=words(raw)
    here=terms[position][:12].capitalize() if position<len(terms) else ""
    text=[]
    for k in pattern:
        if k==0:
            break
        text.append(here if k==COPY else ALPHABET[k])
    # A failed emission has a physical blank stimulus. Never restore a
    # correct value or role at this stage.
    return "".join(text)[:80] or " "
