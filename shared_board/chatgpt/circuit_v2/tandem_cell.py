"""TANDEM. Fresh comparison of the large electrical Rail with a causal decoder.

A visit begins with a boundary. Padded training positions follow the last target.
Incremental inference holds inactive stream states and never re-feeds a prompt.
"""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_cell import Rail,torch,nn,F,norm,VOCAB,SIZES
FAMILIES=("rail","causal")
HEAD=64
TOTAL=51788800


def turn(x,cs,sn):
    a,b=x.float().chunk(2,-1)
    return torch.cat((a*cs-b*sn,b*cs+a*sn),-1).to(x.dtype)


class Block(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.drive=old.drive
        self.port=old.port
        self.mix=old.mix
        self.back=old.back
        self.first=nn.Parameter(torch.ones_like(old.lag))
        self.second=nn.Parameter(torch.ones_like(old.leak))

    def forward(self,x,cs,sn,mask,earlier=None):
        b,n,d=x.shape
        q,k,v=self.drive(norm(x)*self.first).reshape(b,n,3,d//HEAD,HEAD).transpose(1,3).unbind(2)
        q,k=(turn(a,cs,sn)for a in (q,k))
        if earlier is not None:
            k=torch.cat((earlier[0],k),dim=2)
            v=torch.cat((earlier[1],v),dim=2)
        weights=(q@k.transpose(-1,-2)).float()*(HEAD**-.5)
        prob=weights.masked_fill(~mask,-torch.inf).softmax(-1)
        h=(prob.to(v.dtype)@v).transpose(1,2).reshape(b,n,d)
        x=x+self.port(h).float()
        a,p=self.mix(norm(x)*self.second).chunk(2,-1)
        return x+self.back(F.silu(a)*p).float(),(k,v)


class Causal(nn.Module):
    def __init__(self,rail):
        super().__init__()
        self.d=rail.d
        self.depth=rail.depth
        self.embedding=rail.embedding
        self.layers=nn.ModuleList(Block(m)for m in rail.layers)
        self.register_buffer("frequency",10000.**(-torch.arange(0,HEAD,2)/HEAD))

    def project(self,tokens,position,mask,previous):
        x=self.embedding(tokens)*math.sqrt(self.d)
        phase=position.unsqueeze(1).unsqueeze(-1)*self.frequency
        cs,sn=phase.cos(),phase.sin()
        states=[]
        for layer,kv in zip(self.layers,previous,strict=True):
            x,data=layer(x,cs,sn,mask,kv)
            states.append(data)
        return norm(x),tuple(states)

    def sense(self,tokens):
        # No packed visits. Position zero is always the origin.
        t=tokens.size(1)
        pos=torch.arange(t,device=tokens.device)
        mask=(pos[None,:]<=pos[:,None])[None,None,:,:]
        return self.project(tokens,pos[None,:],mask,[None]*self.depth)

    def advance(self,tokens,state,valid):
        if state is None:
            history=valid.new_empty(len(tokens),0)
            kv=[None]*self.depth
        else:history,kv=state
        full=torch.cat((history,valid[:,None]),1)
        pos=history.sum(1,True)
        h,new=self.project(tokens[:,None],pos,full[:,None,None,:],kv)
        return h[:,0],(full,new)


def make(seed,family,size="large"):
    assert seed in (1,2,3)and family in FAMILIES
    torch.manual_seed(677279+104729*seed)
    model=Rail(size,fast=False)
    if family=="causal":model=Causal(model)
    d,l=SIZES[size]
    n=VOCAB*d+l*(10*d*d+2*d)
    assert sum(p.numel()for p in model.parameters())==n
    if size=="large":assert n==TOTAL
    return model


def learn(model,x,y):
    hidden,_=model.sense(x)
    records=y>=0
    target=y[records]
    logits=F.linear(hidden[records],model.embedding.weight).float()
    return F.cross_entropy(logits,target),logits.detach(),target


def out(model,tokens,state,valid):
    # All streams begin on the boundary, then padding can occur between turns.
    # The padding operations never enter the live state or the attention denominator.
    if isinstance(model,Causal):
        h,state=model.advance(tokens,state,valid)
    else:
        h,new=model.sense(tokens[:,None],state)
        h=h[:,0]
        if state is not None:
            new=tuple(tuple(torch.where(valid[:,None],v,m)for v,m in zip(a,b,strict=True))
                      for a,b in zip(new,state,strict=True))
        state=new
    return F.linear(h,model.embedding.weight).float(),state


def transitions(model,b,t,active):
    """Per forward matrix multiply-add estimates, without weights' elementwise operations."""
    d=model.d
    common=2*(b*t*model.depth*10*d*d+active*d*VOCAB)
    attention=4*b*t*t*d*model.depth*int(isinstance(model,Causal))
    return common,attention
