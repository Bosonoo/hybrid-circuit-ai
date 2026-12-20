"""Transient conductance for visible type. No trained text response supplied.

The first two phase levels track the interior and exterior page edge.
The others give the distance in word pieces since the return contact.
All persistent state is numerical. A step only reads the current contact.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from book_cell import VOCAB,norm
from book_residual import Residual,pack_index

SLOTS=16
WIDTH=128
MASK=3804767


def letters(codec,adjust):
    # A common token with leading whitespace sometimes has no twin electrode.
    # All rows use the same transducer, including punctuation and non-ASCII.
    rows=[]
    for k in range(VOCAB):
        if k<8:
            rows.append(())
            continue
        word=codec.decode([k-8])
        if adjust and word.startswith(" "):
            units=tuple(v+8 for v in codec.encode(word.lstrip(" ")).ids)
        else:
            units=(k,)
        rows.append(units)
    assert all(all(8<=v<VOCAB for v in row) for row in rows)
    return rows


def alphabet():
    g=torch.Generator().manual_seed(MASK)
    codes=torch.randint(2,(VOCAB,WIDTH),generator=g).float()*2.-1.
    codes[:8].zero_()
    return codes


def last_voltage(body,symbols,previous):
    if not isinstance(body,Residual):
        return body.sense(symbols,previous)
    # Same recurrent path as the residual GRU up to the tied vocabulary.
    x=body.embedding(symbols)*math.sqrt(body.d)
    index=pack_index(symbols) if symbols.size(1)>1 else None
    start=symbols.eq(0)
    state=[]
    for block,old in zip(body.blocks,previous,strict=True):
        x,new=block(x,old[0],start,index)
        state.append(new)
    return norm(x),tuple(state)


class Projection(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.current=nn.Linear(d,SLOTS*3+1)
        nn.init.zeros_(self.current.weight)
        nn.init.zeros_(self.current.bias)

    def forward(self,v,board,time,grid):
        # A fixed global shunt competes with 16 learned row conductances.
        # Both fixed positions and positions relative to the response clock
        # can contribute. No clock uniquely specifies the desired position.
        act=self.current(v)
        fixed,diagonal,level=act.split((SLOTS,SLOTS*2,1),1)
        x=torch.arange(SLOTS,device=v.device)[None,:]
        slot=x+SLOTS-time.clamp(0,SLOTS)[:,None]
        potential=fixed+diagonal.gather(1,slot)
        carry=F.softplus(potential-.5).square()*board[:,:,0].ne(0.)
        g=carry/(.5+carry.sum(-1,keepdim=True))
        light=torch.bmm(g[:,None,:],board)[:,0]
        return F.linear((30./WIDTH)*torch.tanh(level)*light,grid)


class Typecase(nn.Module):
    def __init__(self,body,lookup,mode="normal"):
        super().__init__()
        self.body=body
        self.d=body.d
        self.body.eval().requires_grad_(False)
        self.head=Projection(body.d)
        self.register_buffer("grid",alphabet(),persistent=False)
        self.lookup=lookup
        assert mode in ("normal","silent","crossed")
        self.mode=mode

    def initial(self,n):
        v=self.grid.new_zeros
        return self.body.initial(n)+((v(n,SLOTS*WIDTH),v(n,2)),)

    def trace(self,symbols,past,mask=None):
        # The CPU implementation simulates deterministic writing of the
        # contact pattern. Previous state is always left untouched.
        n,t=symbols.shape
        assert symbols.device.type=="cpu"
        bank=past[0].detach().numpy().copy().reshape(n,SLOTS,WIDTH)
        clocks=past[1].detach().numpy().copy()
        grid=self.grid.numpy()
        take=None if mask is None else mask.numpy()
        idx=[]
        times=[]
        entries=[]
        for b,seq in enumerate(symbols.tolist()):
            phase,used=map(int,clocks[b])
            for j,k in enumerate(seq):
                if k<5:
                    if phase or used:
                        bank[b].fill(0.)
                    used=phase=0
                elif k==7:
                    if phase==-2:
                        phase=-1
                    else:
                        phase=-2
                        used=0
                        bank[b].fill(0.)
                elif k==5 and phase==-1:
                    phase=1
                elif phase==-2 and k>=8:
                    for v in self.lookup[k]:
                        if used==SLOTS:
                            bank[b,:-1]=bank[b,1:].copy()
                            used-=1
                        bank[b,used]=grid[v]
                        used+=1
                elif phase>0:
                    phase=min(SLOTS+1,phase+1)
                if used and (phase==-1 or phase>0) and (take is None or take[b,j]):
                    idx.append(b*t+j)
                    times.append(max(0,phase-1))
                    entries.append(bank[b].copy())
            clocks[b]=(phase,used)
        positions=torch.tensor(idx,dtype=torch.long)
        signals=torch.from_numpy(np.asarray(entries,dtype=np.float32).reshape(-1,SLOTS,WIDTH))
        age=torch.tensor(times,dtype=torch.long)
        if self.mode=="crossed":
            signals=signals.roll(17,-1)
        state=(torch.from_numpy(bank.reshape(n,-1)),torch.from_numpy(clocks))
        return positions,signals,age,state

    def forward(self,tokens,previous=None):
        if previous is None:
            previous=self.initial(len(tokens))
        v,next_body=last_voltage(self.body,tokens,previous[:-1])
        base=F.linear(v,self.body.embedding.weight)
        pos,board,age,state=self.trace(tokens,previous[-1])
        if self.mode!="silent" and len(pos):
            extra=self.head(v.flatten(0,1)[pos],board,age,self.grid)
            adjusted=base.flatten(0,1).index_add(0,pos,extra)
            base=adjusted.view_as(base)
        return base,next_body+(state,)
