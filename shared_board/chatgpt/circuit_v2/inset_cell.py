"""INSET. Internal electrical page contacts on the frozen writing transition."""
from typing import NamedTuple
import math
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from book_cell import norm
from wholeword_cell import signs

WIDTH=32
ROWS=32
DIGITS=10
LINES=16
KEY=32
FEATURE=2*WIDTH+8
TOTAL=KEY+DIGITS*LINES
GAIN=4.


class Sheet(NamedTuple):
    x:torch.Tensor
    pieces:torch.Tensor


class Reading(NamedTuple):
    value:torch.Tensor
    evidence:torch.Tensor
    enable:torch.Tensor
    release:torch.Tensor
    level:torch.Tensor


def ascii_light(s):
    """Display calibration for training. Evaluation of real pages uses the measured currents."""
    return np.frombuffer(s.encode("ascii"),np.uint8).astype(np.int16)-32


class Pins:
    def __init__(self,weight,port):
        self.port=port
        self.words=norm(weight.detach().cpu().float())[:,:WIDTH].contiguous()
        self.words[:8].zero_()

    def lexeme(self,word):
        seq=[int(x) for x in self.port.encode(word)]
        assert seq and all(x>=8 for x in seq)
        return seq

    def encode(self,raw):
        assert raw.ndim==1 and len(raw)<=288 and (not len(raw) or raw.min()>=0 and raw.max()<=94)
        b=(raw+32).astype(np.uint8).tobytes()
        pairs=np.zeros((ROWS,2),np.int32)
        letters=np.zeros((ROWS,DIGITS),np.int32)
        flags=np.zeros((ROWS,8),np.float32)
        for j,word in enumerate(re.finditer(rb"[A-Za-z]+",b)):
            if j>=ROWS:
                break
            a,e=word.span()
            ids=self.lexeme(raw[a:e])
            pairs[j]=ids[0],ids[-1]
            label=(ids+[3])[:DIGITS]
            letters[j,:len(label)]=label
            flags[j]=[65<=b[a]<=90,min(16,e-a)/16.,e<len(b) and b[e] in b".!?",
                      e<len(b) and b[e]==44,math.exp(-j),math.exp(-j/4.),math.exp(-j/16.),1.]
        em=self.words[torch.from_numpy(pairs)].flatten(1)
        return Sheet(torch.cat((em,torch.from_numpy(flags)),1),torch.from_numpy(letters))


def sheets(records):
    return Sheet(*(torch.stack(col,0) for col in zip(*records,strict=True)))


class Inset(nn.Module):
    """The keys and page shunt learn. The values share WHOLEWORD's electrical alphabet."""
    def __init__(self):
        super().__init__()
        self.register_buffer("alphabet",signs(),persistent=False)
        self.receive=nn.Linear(FEATURE,48)
        self.local=nn.Linear(5*48,KEY)
        self.topic=nn.Linear(48*3,KEY)
        self.intent=nn.Linear(KEY+1,2)
        self.offset=nn.Parameter(torch.zeros(KEY))
        nn.init.zeros_(self.intent.weight)
        nn.init.zeros_(self.intent.bias)

    def signals(self,x):
        # Strengthen eight simple contact features to be on the word channel scale.
        y=torch.cat((x[...,:-8],x[...,-8:]*3.),-1)
        return torch.tanh(self.receive(y))*x[...,-1:]

    def deposit(self,x,pieces):
        assert x.shape[1:]==(ROWS,FEATURE) and pieces.shape[1:]==(ROWS,DIGITS)
        z=F.pad(self.signals(x),(0,0,2,2))
        near=torch.cat([z[:,k:k+ROWS] for k in range(5)],-1)
        key=self.local(near).tanh()*x[...,-1:]
        values=self.alphabet[pieces]*pieces.ne(0).unsqueeze(-1)
        # A single fixed view charges 32 x 192 complementary signed conductances.
        return torch.cat((key,values.flatten(2)),-1)

    def attend(self,bank,question):
        q=self.signals(question)
        mean=q.sum(1)/question[:,:,-1:].sum(1).clamp_min(1.)
        peak=q.max(1).values
        topic=self.topic(torch.cat((q[:,0],peak,mean),-1)).tanh()
        keys=bank[:,:,:KEY]
        letters=bank[:,:,KEY:].view(-1,ROWS,DIGITS,LINES)
        present=letters[:,:,0,0].abs()
        # Competing positive conductances, with a fixed leak to the neutral rail.
        pressure=torch.einsum("bik,bk->bi",keys,topic+self.offset.tanh())
        g=F.softplus(pressure-1.).square()*present
        shares=g/(.25+g.sum(1,keepdim=True))
        level=shares.sum(1)
        spelling=torch.bmm(shares[:,None],letters.flatten(2)).view(-1,DIGITS,LINES)
        use,release=self.intent(torch.cat((topic,level[:,None]),1)).unbind(1)
        return Reading(spelling,shares,use,release,level)

    def forward(self,x,pieces,question):
        return self.attend(self.deposit(x,pieces),question)

    def currents(self,field):
        vocab=GAIN*F.linear(field.value,self.alphabet)
        stop=vocab.softmax(-1)[...,3]
        remain=F.pad((1.-stop).cumprod(1)[:,:-1],(1,0),value=1.)
        gate=(2.*field.enable.sigmoid()-1.).clamp_min(0.)*(field.level>0.)
        strength=gate[:,None]*remain*(1.-stop*field.release.sigmoid()[:,None])
        return vocab,strength

    def combine(self,z,table,k):
        if k>=DIGITS:
            return z
        voltage,g=table
        w=g[:,k:k+1]
        use=w>0.
        if not use.any():
            return z
        mixed=torch.logaddexp(z.log_softmax(-1)+torch.log1p(-w),
                              voltage[:,k].log_softmax(-1)+w.log())
        return torch.where(use,mixed,z)

    def initial(self,n):
        return self.offset.new_zeros(n,ROWS,TOTAL)

def practice_loss(net,field,labels,release):
    word=labels[:,0]>0
    codes=net.alphabet[labels]
    # Supervise desired output spelling including its stop. No pointer or location label.
    m=labels.gt(0)
    error=(field.value-codes).square().mean(-1)
    letters=((error*m).sum(1)/m.sum(1).clamp_min(1.)).sum()/word.sum().clamp_min(1.)
    use=F.binary_cross_entropy_with_logits(field.enable,word.float())
    free=F.binary_cross_entropy_with_logits(field.release,release.float(),reduction="none")
    free=(free*word).sum()/word.sum().clamp_min(1.)
    return 4.*letters+use+free,torch.stack((letters,use,free)).detach()
