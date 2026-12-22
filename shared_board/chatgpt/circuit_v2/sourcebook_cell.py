"""SOURCEBOOK. One controller, four addressed signed values, two external options.

The actor receives only the current word surface and its observed channel.
Neither the question type nor the meaning of a word is a feature.
"""
from pathlib import Path
import sys
import hashlib
import re
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

LIMIT=16
DIM=40
LEX=16
ROWS=4
CODE=12
SELF,OWNER,FILE=0,1,2


class State(NamedTuple):
    volts:torch.Tensor
    values:torch.Tensor


def symbols(text):
    return [m.group() for m in re.finditer("[A-Za-z]+",text)][:LIMIT]


def signature(word):
    # Fixed lexical contacts. Identical spelling in any channel gives identical currents.
    b=hashlib.shake_128(("sourcebook_"+word.lower()).encode("ascii")).digest(4)
    return np.unpackbits(np.frombuffer(b,np.uint8)).astype(np.float32)*2-1


def features(text):
    x=np.zeros((LIMIT,DIM),np.float32)
    for j,m in enumerate(re.finditer("[A-Za-z]+",text)):
        if j>=LIMIT:
            break
        w=m.group()
        c=text[m.end():m.end()+1]
        x[j,:32]=signature(w)
        x[j,32:]=(float(w[0].isupper()),float(w.isupper()),min(len(w),16)/16.,
                  c==",",c in (".","!","?"),int(j==0),1./(j+1),1.)
    return x


def voltage(word):
    # Signed six-bit letters. Zero is the end contact. No list of available words.
    code=np.zeros(CODE,np.int32)
    values=[ord(w)-64 if "A"<=w<="Z" else ord(w)-70 for w in word[:CODE-1]]
    assert all(0<k<=52 for k in values)
    code[:len(values)]=values
    signs=((code[:,None]>>np.arange(6))&1)*2-1
    return signs.astype(np.float32).reshape(-1)


def surface(text):
    x=features(text)
    value=np.zeros((LIMIT,CODE*6),np.float32)
    for i,w in enumerate(symbols(text)):
        value[i]=voltage(w)
    return x,value


def letters(v):
    assert v.shape==(CODE*6,)
    unknown=(np.abs(v)<1e-6).reshape(CODE,6).any(-1)
    out=(v.reshape(CODE,6)>0).astype(int).dot(1<<np.arange(6))
    word=""
    for blank,k in zip(unknown,out,strict=True):
        if blank or k>52:
            return "?"
        if not k:
            return word
        word+=chr(k+64 if k<=26 else k+70)
    return "?"


class Cell(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ("circuit","gru")
        self.kind=kind
        self.width=32 if kind=="circuit" else 24
        self.local=nn.Linear(3*DIM,LEX)
        self.location=nn.Linear(LEX,ROWS+1)
        inputs=3*LEX+3
        if kind=="circuit":
            self.drive=nn.Linear(inputs+self.width,self.width*2)
        else:
            self.drive=nn.GRUCell(inputs,self.width)
        self.hold=nn.Linear(self.width,ROWS)
        self.read=nn.Linear(self.width,ROWS+2)

    def empty(self,n,columns=CODE*6):
        return State(self.read.bias.new_zeros(n,self.width),
                     self.read.bias.new_zeros(n,ROWS,columns))

    def sense(self,x):
        keep=x[..., -1:]
        y=F.pad(x,(0,0,1,1))
        near=torch.cat((y[:,:-2],x,y[:,2:]),-1)
        z=self.local(near).tanh()*keep
        # A completely blank panel contributes no letter charge.
        score=self.location(z).masked_fill(keep.eq(0),-1e4)
        weights=score.softmax(1)*keep
        observed=torch.cat((z[:,0],z.amax(1),z.sum(1)/keep.sum(1).clamp_min(1)),1)
        return observed,weights.transpose(1,2)

    def pulse(self,z,source,old):
        x=F.pad(z,(0,3))
        x[:,-3+source]=1.
        if self.kind=="gru":
            return self.drive(x,old)
        g,u=self.drive(torch.cat((x,old),1)).chunk(2,1)
        # One exact RC interval with positive conductance and bounded equilibrium.
        contact=-torch.expm1(-F.softplus(g))
        return old+contact*(u.tanh()-old)

    def charge(self,observed,attention,values,source,s):
        v=self.pulse(observed,source,s.volts)
        add=self.hold(v).sigmoid().unsqueeze(-1)
        pressure=torch.bmm(attention[:,:ROWS],values)
        charge=s.values+add*(pressure-s.values)
        return State(v,charge)

    def decide(self,z,s):
        # Same owner transition as an update. The previous values remain readable.
        v=self.pulse(z,OWNER,s.volts)
        return self.read(v).softmax(-1)

    def tick(self,x,values,source,s):
        z,a=self.sense(x)
        v=self.pulse(z,source,s.volts)
        r=self.read(v).softmax(-1)
        addition=self.hold(v).sigmoid().unsqueeze(-1)
        y=torch.bmm(a[:,:ROWS],values)
        receipt=State(v,s.values+addition*(y-s.values))
        result=torch.bmm(r[:,None,2:],s.values).squeeze(1)
        return receipt,r,result

    def inspect(self,x,values):
        # This path requires a real display. Only a selected inspection sees it at test.
        _,a=self.sense(x)
        return torch.bmm(a[:,ROWS:],values).squeeze(1)

    @staticmethod
    def route(read):
        # Ordinary writer, open screen, use held evidence.
        return torch.cat((read[:,:2],read[:,2:].sum(1,keepdim=True)),1).argmax(1)
