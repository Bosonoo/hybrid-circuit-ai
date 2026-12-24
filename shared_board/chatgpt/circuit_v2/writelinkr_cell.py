"""WRITELINKR. A persistent read can influence each subsequent piece.

The intake takes only an observed owner post. The ordinary token tick
keeps all old recurrent state and sees the model's actual issued pieces.
There is no word selection, forced verb, answer or prompt lookup here.
"""
from pathlib import Path
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondpost_cell as post
import rattan_cell as base
from whetstone_cell import RANK,LIMIT
from towline_cell import DRAWS


V=131
FIELD=V*(V+1)
ARMS=("twice","once","current","gru")
ALL=("linked",)+ARMS
H=4
SIZE=24
SEED=8401355


def propagate(reader,view):
    assert tuple(view.shape[1:])==(V+1,V)and reader.recent and not reader.pooled
    matrix=view[:,1:]
    edges=matrix-torch.diag_embed(matrix.diagonal(dim1=1,dim2=2))
    first=(edges @ reader.drive.tanh()).tanh()
    second=(edges @ (first*reader.relay.tanh())).tanh()
    return torch.cat((first,second),-1)


def channels(reader,x):
    a=x.transpose(1,2)
    return 9.*(a+a @ reader.mix)


def hear(port,old,x,features):
    # old and output are numerical. No past strings.
    fresh=port.net.hear(x)
    g,_=port.permission(features,None)
    new,view=post.combine(old,fresh,g)
    return new,view,fresh,g


class Return(nn.Module):
    def __init__(self,a):
        super().__init__()
        assert a in ALL
        self.kind=a
        self.blend=nn.Parameter(.7*torch.randn(H,2*DRAWS))
        self.layer=nn.GRUCell(H*V,SIZE) if a=="gru"else nn.Linear(H*V,64)
        self.effect=nn.Linear(SIZE if a=="gru" else 64,RANK,bias=False)
        nn.init.zeros_(self.effect.weight)
        self.count=sum(x.numel()for x in self.parameters())
        assert self.count==(44272 if a=="gru"else 45952)

    def connect(self,x):
        assert x.shape[1:]==(2*DRAWS,V)
        if self.kind=="once":x=x[:,:DRAWS].repeat(1,2,1)
        # Signed normalisation is the single registered change.
        q=self.blend.softmax(-1) @ x
        p=q*torch.rsqrt(1.+q.square().sum(-1,keepdim=True))
        return p.flatten(1)

    def forward(self,activity,prior):
        assert prior.shape==(len(activity),SIZE)
        if self.kind=="gru":
            z=next_state=self.layer(activity,prior)
        else:
            z=self.layer(activity).tanh()
            next_state=prior
        pulse=4.*(self.effect(z)/4.).tanh()
        if self.kind=="linked":pulse=torch.zeros_like(pulse)
        return pulse,next_state


def create(i,a):
    assert i in (1,2,3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED+i)
        return Return(a)


def modulation(link,preview,live,extra):
    a=link.ear(preview).tanh()
    b=(link.what(live)+extra).tanh()
    return LIMIT*(link.speak(a*b)/LIMIT).tanh()


class Author(nn.Module):
    """One saved state. Only the examiner may change a piece of it."""
    def __init__(self,author,port,layer,words):
        super().__init__()
        self.writer=author
        self.port=port
        self.layer=layer
        self.lex={w:j for j,w in enumerate(words)}
        assert len(self.lex)==V

    def initial(self,n):
        blank=self.port.net.initial(n).flatten(1)
        return ((blank,blank.new_zeros(n,RANK),blank.new_zeros(n,SIZE)),)+self.writer.initial(n)

    def intake(self,state,observed):
        old=state[:,:FIELD].reshape(-1,V+1,V)
        x,_,f=post.encode(observed,self.lex)
        new,view,fresh,g=hear(self.port,old,x,f)
        evidence=fresh if self.layer.kind=="current"else view
        z=propagate(self.port.net,evidence)
        u=self.layer.connect(channels(self.port.net,z))
        tail=FIELD+RANK
        change,r=self.layer(u,state[:,tail:tail+SIZE])
        return torch.cat((new.flatten(1),change,r,state[:,tail+SIZE:]),1),g

    def forward(self,token,state):
        raw,tail=self.writer.stage(token,state[1:])
        events=self.writer.interaction
        sense=events.feature(raw,token[:,0].eq(2))
        cue=torch.cat((base.reduce(tail[-1][-1]),self.writer.evidence(tail)),1)
        delta=modulation(events,sense,cue,state[0][1])
        value=raw+torch.zeros_like(raw).index_copy_(-1,events.cols,delta)
        return value[:,None],(state[0],)+tail
