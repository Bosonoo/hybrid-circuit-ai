"""KNOTWORK. Causal piece currents. No ranks, correct prefix or targets in decode."""
from pathlib import Path
import sys
import math
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from towline_cell import Through,Plain,count,DRAWS
from knotwork_cases import GAIN,MAX,FADE

FULL=4096


class Memory(Through):
    def __init__(self,width,recent,pool):
        super().__init__(width,pool)
        self.recent=recent

    def select(self,s,recency,one=False):
        v=s[:,0]
        m=v[:,:,None]*v[:,None] if self.pooled else s[:,1:]
        m=m-torch.diag_embed(m.diagonal(dim1=1,dim2=2))
        x=(m@self.drive.tanh()).tanh()
        z=(m@(x*self.relay.tanh())).tanh()
        if self.recent:
            near=recency+.1*v
            v=near*(v.sum(-1,keepdim=True)/near.sum(-1,keepdim=True).clamp_min(1.e-7))
        q=(v@self.query).softmax(-1)
        a=(torch.cat((x,x if one else z),2)*q[:,None]).sum(-1)
        return 9.*(a+a@self.mix)


def make(i,arm,width):
    torch.manual_seed(705927+i)
    model=Memory(width,arm in ("recent","pool","mispaired"),arm in ("pool","uniformpool"))
    if arm=="gru":return Plain(width,count(model))
    return model


def read(net,s,r,one=False):
    if isinstance(net,Plain):
        assert not one
        return net.read(s)
    return net.select(s,r,one)


class Letters:
    def __init__(self,pieces,gain=GAIN):
        assert pieces.dtype==torch.long and pieces.ndim==2 and pieces.size(1)==MAX
        self.words=pieces
        self.gain=gain
        self.last=int((pieces>=0).sum(1).max())
        # Compressed equivalent of scattered vocabulary logits. All omitted
        # outputs receive zero current, with their full mass in the denominator.
        self.terms=pieces[pieces>=0].unique(sorted=True)
        assert self.terms[0]==3 and self.terms[-1]<FULL
        self.zero=FULL-len(self.terms)
        self.index=torch.searchsorted(self.terms,pieces)
        self.addr=F.one_hot(self.index,len(self.terms)).float()*(pieces>=0).unsqueeze(2)
        self.addr=self.addr.transpose(0,1).contiguous()

    def next(self,weights,step):
        return (weights@self.addr[step])*self.gain

    def add(self,raw,weights,step):
        # When used with the writer, every natural logit remains in place.
        return raw.index_add(1,self.terms,self.next(weights,step))

    def loss(self,activation,wanted,full=False):
        scores=activation.softmax(1)
        total=scores.new_zeros(len(scores))
        seen=scores.new_ones(scores.shape)
        for k in range(min(self.last,wanted.size(1))):
            gold=wanted[:,k]
            if (gold<0).all():break
            current=self.next(scores*seen,k)
            if full:
                logits=current.new_zeros(len(current),FULL).index_add(1,self.terms,current)
                risk=F.cross_entropy(logits,gold,ignore_index=-1,reduction="none")
            else:
                off=current.new_full((len(current),1),math.log(self.zero))
                label=torch.searchsorted(self.terms,gold.contiguous())
                risk=F.cross_entropy(torch.cat((current,off),1),label,reduction="none")*(gold>=0)
            total=total+risk
            # Only teacher-forced practice has a gold prefix.
            seen=seen*(self.words[:,k].unsqueeze(0)==gold[:,None])
        return (total/wanted.ge(0).sum(1).clamp_min(1)).mean()

    def decode(self,activation):
        mass=activation.softmax(1)
        guess=torch.full((len(mass),MAX),-1,dtype=torch.long)
        tie=torch.zeros(len(mass),dtype=torch.bool)
        living=torch.ones_like(tie)
        margin=mass.new_zeros(len(mass))
        identical=mass.new_zeros(len(mass))
        for k in range(MAX):
            # Dense argmax, including all unpowered outputs.
            logits=self.add(mass.new_zeros(len(mass),FULL),mass,k)
            best,where=logits.max(-1)
            lead=logits.topk(2,dim=-1).values
            tie|=living&(lead[:,0]==lead[:,1])
            if k==0:
                margin=lead[:,0]-lead[:,1]
                identical=logits.softmax(1).amax(1)
            guess[living,k]=where[living]
            living&=where.ne(3)
            if not living.any():break
            mass=mass*(self.words[:,k].unsqueeze(0)==where[:,None])
        return guess,tie,margin,identical


def feed_word(net,state,pending,decay,index):
    # A word without an input contact cannot supply evidence.
    if index>=0:
        pending[:,index]=1.
        decay.mul_(FADE)
        decay[:,index]=1.
    return state,pending,decay


def separator(net,state,pending,decay):
    return net.advance(state,pending),torch.zeros_like(pending),decay
