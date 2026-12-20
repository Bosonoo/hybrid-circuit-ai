"""Learn to read the same object direction from a picture and a string.

No category table, role annotations or correct name are supplied at inference.
The original letter features, local filters and recurrent cells are shared.
"""
import math
import torch
import numpy as np

from torch import nn
from torch.nn import functional as F
from tableau_cell import Slate,Observer,letters,line,lattice,symbols,empty
from parcel_cell import State


class Contact(nn.Module):
    def __init__(self):
        super().__init__()
        self.select=nn.Linear(32,1,bias=False)
        self.object=nn.Linear(32,8)
        self.offset=nn.Linear(192,8)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def address(self,rows,sensor):
        rows=rows.long()
        active=rows[...,0]>0
        x=(sensor.letters(rows+sensor.places)*(rows>0).unsqueeze(-1)).sum(-2)*.5
        scale=self.select(x).squeeze(-1).masked_fill(~active,-1.e4).softmax(1)
        subject=torch.bmm(scale[:,None],x).squeeze(1)
        key=F.normalize(F.softplus(self.object(subject)),dim=-1,eps=1e-6)
        return key,scale,x,active

    def stimulus(self,rows,sensor):
        key,scale,x,active=self.address(rows,sensor)
        v=x*(1-scale[:,:,None])
        pad=F.pad(v,(0,0,1,1))
        local=torch.cat([pad[:,:-2],v,pad[:,2:]],-1)
        f=F.silu(sensor.local(local))
        meter=sensor.meter(f).transpose(1,2)[:,2:]
        weights=meter.masked_fill(~active[:,None],-1.e4).softmax(-1)
        cues=torch.bmm(weights,f).flatten(1)
        return key,cues,scale

    def forward(self,rows,core,s):
        content,cues,_=self.stimulus(rows,core.listener)
        h=s.slow
        current=h.new_zeros((len(h),96))
        for _ in range(4):
            h=core.cell(torch.cat([cues,current],dim=-1),h)
            r=torch.cat([cues,h],dim=-1)
            old=core.address(r)[:,128:192].reshape(-1,8,8).sum(-1)/math.sqrt(8)
            role=F.normalize(F.softplus(old+self.offset(r)),dim=1,eps=1e-6)
            key=(content[:,:,None]*role[:,None,:]).flatten(1)
            current=torch.bmm(key[:,None],s.bank).squeeze(1)
        # The known question page admits a read, no new assertion.
        return State(h,s.bank,s.commits),12.*current.reshape(-1,3,32)[:,:,:26]


class Easel(Slate):
    def __init__(self,root,family,seed):
        super().__init__(root,family,seed,True)
        self.contact=Contact()

    def forward(self,images,names,question):
        s=self.core.start(len(images))
        q=s.commits
        for img in images.unbind(1):
            s,q,_,_=self.exposure(img,names,s,q)
        return self.contact(question,self.core,s)[1]

    def pairing(self,patches,tokens):
        x=self.eye.key(F.silu(self.eye.field(patches)))
        pictures=F.normalize(F.softplus(x[:,:8]),dim=-1,eps=1e-6)
        text=self.contact.address(tokens,self.core.listener)[0]
        return pictures@text.T


class Reader(Observer):
    def query(self,rgb,s):
        # Page colour and sampling bands are inherited assistance.
        text=letters(line(self.w,rgb,68))
        loc=lattice(rgb)
        if text is None or loc is None:
            return s._replace(fault=3)
        caps=symbols(self.w,rgb,loc)
        if caps is None:
            return s._replace(fault=4)
        pixels=torch.from_numpy(text[None])
        r,ans=self.core.contact(pixels,self.core.core,s.role)
        code=ans[0].argmax(-1).numpy().astype(np.int16)+65
        pen=s.hand._replace(phase=1,keys=caps,place=loc,expected=code)
        return s._replace(role=r,hand=pen,prior=empty(),seen=empty(),steady=0)
