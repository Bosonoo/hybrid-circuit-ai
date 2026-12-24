"""FLYKEEP. Change the charging rule within the short response pathway."""
import torch
from torch import nn
import flykeep_cases as d
import flydual_cell as parent
from flydual_cell import (D,RC,GRU,EYE,KINDS,count,sense,
                          loss,emit,integrate,observed,scan)

ARMS=("half","charge","gain")


class Reader(parent.Reader):
    def __init__(self,i,f,arm):
        super().__init__(i,f,"product")
        assert arm in ARMS
        self.arm=arm
        self.mix=None
        if arm!="half":
            self.mix=nn.Linear(EYE,D)
            nn.init.zeros_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)
        self.n=sum(a.numel()for a in self.parameters())
        assert self.n==count(self.h,f)+(arm!="half")*(EYE+1)*D

    def flow(self,x,start=None):
        t,b=x.shape
        words=sense(x)
        # Hold the two local voltages exactly without a new symbol. The memory fields
        # below always receive the full sequence, including all blank ticks.
        z=words.reshape(t,12*b,EYE)
        h=z.new_zeros((12*b,self.h+D))if start is None else start.reshape(12*b,self.h+D)
        active=(x>0)[:,:,None].expand(-1,-1,12).reshape(t,12*b,1)
        raw,aim=self.trace(z).chunk(2,-1)
        u=aim.tanh()
        gate=0.5 if self.mix is None else 0.02+0.96*self.mix(z).sigmoid()
        if self.arm=="gain":raw=raw*(0.5+gate)
        v=raw.tanh()
        g=gate if self.arm=="charge"else z.new_full(v.shape,.5)
        hidden,old=h.split((self.h,D),1)
        trace=[]
        for stimulus,now,pre,let,m in zip(z,u,v,active,g,strict=True):
            link=now*old
            eye=torch.cat((stimulus,link),-1)
            if self.family=="rc":
                k,n=self.cell(torch.cat((eye,hidden),1)).chunk(2,-1)
                nxt=hidden+k.sigmoid()*(n.tanh()-hidden)
            else:nxt=self.cell(eye,hidden)
            hidden=torch.where(let,nxt,hidden)
            old=torch.where(let,(1-m)*old+m*pre,old)
            trace.append(torch.cat((hidden,old),-1))
        hist=torch.stack(trace).reshape(t,b,2,6,-1)
        y=self.out(hist[...,:self.h])
        contacts=torch.cat((y[...,0],y[...,1],y[...,2:6].mean(-2)),dim=-1)
        signs=y[...,6].mean(-1)
        query=y[...,7].mean((-2,-1))
        return (contacts,signs,query),hist.flatten(2)
