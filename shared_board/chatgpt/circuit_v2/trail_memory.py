"""One bounded delay line inside the speaker. No parsing or external state."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from core import VOCAB
from seam import Dock
from isolate_read import MutedRail
import thread_memory as t


CELLS=31
WIRES=41
FEATURES=CELLS*WIRES
CUT=t.PREVIOUS+t.EXTRA
KEEP=.025


def codebook(seed):
    g=torch.Generator().manual_seed(2071+seed)
    return (2*torch.randint(2,(VOCAB,WIRES),generator=g)-1).float()/math.sqrt(WIRES)


def propagate(flat,light,active,clear=None):
    """A causal shift with residual charge at each contact."""
    x=flat.reshape(-1,CELLS,WIRES)
    incoming=torch.cat((light[:,None],x[:,:-1]),1)
    future=torch.lerp(incoming,x,KEEP)
    if clear is not None:
        future=future*(1.-clear[:,None,None]).clamp(0.,1.)
    return torch.where(active[:,None],future.flatten(1),flat)


def charge(trace,x,code,line=False):
    assert x.ndim==2
    result=[]
    active=torch.ones_like(x[:,0],dtype=torch.bool)
    for j,light in enumerate(F.embedding(x,code).unbind(1)):
        clear=(x[:,j]==0).float() if line else None
        trace=propagate(trace,light,active,clear)
        result.append(trace)
    return torch.stack(result,1)


class TrailCore(MutedRail):
    per_line=False

    def __init__(self,seed):
        super().__init__(seed)
        self.register_buffer("code",codebook(seed))
        self.onset=nn.Linear(FEATURES,2*t.ROWS)
        self.ending=nn.Parameter(torch.zeros(VOCAB))
        with torch.no_grad():
            self.onset.weight.zero_()
            self.onset.bias.zero_()

    def initial(self,n):
        s=super().initial(n)
        return s._replace(lkey=F.pad(t.extend(s.lkey),(0,FEATURES)))

    def forward(self,sense,st,text=None,valid=None):
        if text is None:
            base=st._replace(lkey=st.lkey[:,:t.PREVIOUS])
            q,out,top=super().forward(sense,base)
            return q._replace(lkey=torch.cat((q.lkey,st.lkey[:,t.PREVIOUS:]),1)),out,top
        assert text.shape[:2]==valid.shape==sense.shape[:2]
        packets=[]
        top=[]
        for k in range(text.shape[1]):
            raw=text[:,k]
            now=F.one_hot(raw,VOCAB).float() if raw.ndim==1 else raw
            active=valid[:,k]
            old=st._replace(lkey=st.lkey[:,:t.PREVIOUS])
            q,_,last=super().forward(sense[:,k:k+1],old,text[:,k:k+1],valid[:,k:k+1])
            clear=now[:,0] if self.per_line else None
            trace=propagate(st.lkey[:,CUT:],now @ self.code,active,clear)
            start=self.onset(trace)
            extra,current,voltage=t.advance(st.lkey[:,:CUT],start,now,self.ending,active)
            vo=torch.lerp(q.vo,current,voltage)
            st=q._replace(lkey=torch.cat((q.lkey,extra,trace),1),vo=vo)
            packets.append(vo)
            top.append(last)
        return st,torch.stack(packets,1)*self.cfb.beta.float(),torch.cat(top,1)


class Trail(Dock):
    def __init__(self,seed):
        super().__init__(seed)
        assert type(self.core) is MutedRail
        bank=self.core.mix
        self.core=TrailCore(seed)
        self.core.mix=bank


class LineTrail(Trail):
    def __init__(self,seed):
        super().__init__(seed)
        self.core.per_line=True
