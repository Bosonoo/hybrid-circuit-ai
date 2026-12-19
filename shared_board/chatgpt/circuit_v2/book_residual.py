"""Residual control. Same depth, output port and visits as Rail."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence
from book_cell import SIZES,VOCAB,norm
from book_control import pack_index


class Unit(nn.Module):
    def __init__(self,d,depth):
        super().__init__()
        self.gate=nn.GRU(d,d,batch_first=True)
        inner=round(4*d/3/16)*16
        self.mix=nn.Linear(d,2*inner,bias=False)
        self.back=nn.Linear(inner,d,bias=False)
        nn.init.normal_(self.mix.weight,std=.72/math.sqrt(d))
        nn.init.normal_(self.back.weight,std=1./math.sqrt(inner*depth))
        self.gain=1/math.sqrt(depth)

    def forward(self,x,last,start,index):
        with torch.autocast(device_type=x.device.type,enabled=False):
            drive=norm(x)
            if index is None:
                y,v=self.gate(drive,(last*(~start))[None])
                state=v[0]
            else:
                perm,reverse,sizes,readers,carry,final=index
                packed=PackedSequence(drive.flatten(0,1)[perm],sizes)
                output,v=self.gate(packed,(last[readers]*carry[:,None]).contiguous()[None])
                y=output.data[reverse].view_as(x)
                state=v[0,final]
        x=x+self.gain*norm(y)
        h,p=self.mix(norm(x)).chunk(2,-1)
        return x+self.back(F.silu(h)*p).float(),(state,)


class Residual(nn.Module):
    def __init__(self,size):
        super().__init__()
        d,l=SIZES[size]
        self.d=d
        self.depth=l
        self.embedding=nn.Embedding(VOCAB,d)
        nn.init.normal_(self.embedding.weight,std=.025)
        self.blocks=nn.ModuleList(Unit(d,l) for _ in range(l))

    def initial(self,n):
        return tuple((self.embedding.weight.new_zeros(n,self.d),) for _ in self.blocks)

    def forward(self,tokens,previous=None,current=None):
        x=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            x=x+current
        if previous is None:
            previous=self.initial(len(tokens))
        visits=pack_index(tokens) if tokens.size(1)>1 else None
        boundary=tokens.eq(0)
        state=[]
        for block,old in zip(self.blocks,previous,strict=True):
            x,new=block(x,old[0],boundary,visits)
            state.append(new)
        return F.linear(norm(x),self.embedding.weight),tuple(state)
