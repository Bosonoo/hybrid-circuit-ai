"""PARCELR. Constrain the product address to separate word and context."""
from pathlib import Path
import sys
import math
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parcel_cell import Parcel,State,charge


class Routed(Parcel):
    def __init__(self,form):
        assert form in ("GP4","PD4")
        super().__init__(form)
        self.preference=nn.Linear(32,1,bias=False)
        self.subject=nn.Linear(32,8)

    def listen(self,x):
        b,t=x.shape[:2]
        rows=x.long().flatten(0,1)
        present=rows[...,0]>0
        eye=self.listener
        vec=(eye.letters(rows+eye.places)*(rows>0).unsqueeze(-1)).sum(-2)*.5
        # Compete among all words. No part-of-speech, spelling or position list.
        weights=self.preference(vec).squeeze(-1).masked_fill(~present,-1.e4).softmax(1)
        common=torch.bmm(weights.unsqueeze(1),vec).squeeze(1)
        winding=F.normalize(F.softplus(self.subject(common)),dim=-1,eps=1e-6)
        vec=vec*(1.-weights[...,None])
        lane=F.pad(vec,(0,0,1,1))
        local=torch.cat((lane[:,:-2],vec,lane[:,2:]),-1)
        features=F.silu(eye.local(local))
        select=eye.meter(features).transpose(1,2)
        factors=select.masked_fill(~present[:,None],-1.e4).softmax(-1)
        glyphs=eye.identity[rows[...,:3]].flatten(-2)
        values=torch.bmm(factors[:,:2],glyphs)
        cues=torch.bmm(factors[:,2:],features)
        stim=torch.cat((cues.flatten(1),winding),-1)
        return stim.reshape(b,t,136),values.reshape(b,t,2,96),weights.reshape(b,t,-1)

    def event(self,stim,values,state):
        h,m,n=state
        content=stim[:,128:]
        context=stim[:,:128]
        read=h.new_zeros((len(h),96))
        for _ in range(4):
            h=self.cell(torch.cat((context,read),dim=1),h)
            ctrl=self.address(torch.cat((context,h),dim=1))
            logits=ctrl[:,:192].reshape(-1,3,8,8).sum(-1)/math.sqrt(8)
            roles=F.normalize(F.softplus(logits),dim=-1,eps=1e-6)
            slots=(content[:,None,:,None]*roles[:,:,None,:]).flatten(-2)
            read=torch.bmm(slots[:,2:],m).squeeze(1)
        gains=.99*torch.sigmoid(ctrl[:,192:]).unsqueeze(-1)
        m=charge(m,slots[:,:2],gains,values,True)
        return State(h,m,n+1),read*12.

    def advance(self,x,state,fresh=True):
        if not fresh:
            return state,state.slow.new_zeros((len(state.slow),3,26))
        stream,values,_=self.listen(x)
        for cue,val in zip(stream.unbind(1),values.unbind(1)):
            state,logits=self.event(cue,val,state)
        return state,logits.reshape(-1,3,32)[:,:,:26]
