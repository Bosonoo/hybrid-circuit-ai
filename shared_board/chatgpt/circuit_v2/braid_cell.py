"""BRAID. Latched relationships may influence every newly produced piece."""
from pathlib import Path
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from writelink_cell import V,FIELD,propagate,channels,hear,post,DRAWS
from whetstone_cell import LIMIT

ARMS=("twice","once","plain","gru")
ALL=("linked",)+ARMS
RANK=48
SIZE=0
ROLES=3
G=57
D=ROLES*V
SEED=845697


class Return(nn.Module):
    def __init__(self,kind,cols):
        super().__init__()
        assert kind in ALL and cols[0]==3
        self.kind=kind
        self.register_buffer("cols",cols.long().clone())
        self.query=nn.Parameter(torch.randn(ROLES,2*DRAWS)*.05)
        self.bias=nn.Parameter(torch.zeros(ROLES,V))
        self.blank=nn.Parameter(torch.full((ROLES,1),5.))
        self.activity=nn.Linear(len(cols)+1,RANK)
        self.speaker=nn.Linear(RANK,len(cols),bias=False)
        nn.init.zeros_(self.speaker.weight)
        if kind=="gru":
            self.reduce=nn.Linear(D,G,bias=False)
            self.storage=nn.GRUCell(G,RANK)
        else:self.storage=nn.Linear(D,RANK*2)
        self.count=sum(v.numel()for v in self.parameters())
        assert self.count==ROLES*(2*DRAWS+V+1)+RANK*(len(cols)*2+2)+(37809 if kind=="gru"else 37824)

    def read(self,x):
        assert x.shape[1:]==(2*DRAWS,V)
        if self.kind=="once":x=x[:,:DRAWS].repeat(1,2,1)
        activity=self.query @ x+self.bias
        score=12.*(activity/12.).tanh()
        levels=torch.cat((score,self.blank.expand(len(x),-1,-1)),2)
        evidence=levels.softmax(-1)[:,:,:V].flatten(1)
        return evidence,levels

    def next(self,x,old):
        if self.kind=="gru":return self.storage(self.reduce(x),old)
        a,z=self.storage(x).chunk(2,dim=1)
        return old+a.sigmoid()*(z.tanh()-old)

    def speak(self,sense,current):
        if self.kind=="linked":return sense.new_zeros(len(sense),len(self.cols))
        proposal=self.activity(sense).tanh()
        change=self.speaker(proposal*current)
        return LIMIT*(change/LIMIT).tanh()


def create(i,a,cols):
    assert i in (1,2,3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED+i)
        return Return(a,cols)


class Author(nn.Module):
    def __init__(self,writer,port,layer,words):
        super().__init__()
        self.writer=writer
        self.port=port
        self.layer=layer
        self.lex=dict(zip(words,range(V),strict=True))
        assert len(self.lex)==V and torch.equal(layer.cols,writer.interaction.cols)

    def initial(self,n):
        blank=self.port.net.initial(n).flatten(1)
        return ((blank,blank.new_zeros(n,RANK)),)+self.writer.initial(n)

    def intake(self,state,observed):
        old=state[:,:FIELD].reshape(-1,V+1,V)
        x,_,f=post.encode(observed,self.lex)
        new,view,_,gate=hear(self.port,old,x,f)
        signal=channels(self.port.net,propagate(self.port.net,view))
        evidence,_=self.layer.read(signal)
        prior=state[:,FIELD:FIELD+RANK]
        change=self.layer.next(evidence,prior)
        return torch.cat((new.flatten(1),change,state[:,FIELD+RANK:]),1),gate

    def forward(self,token,state):
        raw,tail=self.writer.stage(token,state[1:])
        value=self.writer.read(raw,token,tail)
        sense=self.writer.interaction.feature(raw,token[:,0].eq(2))
        delta=self.layer.speak(sense,state[0][1])
        change=torch.zeros_like(value).index_copy_(-1,self.layer.cols,delta)
        return (value+change)[:,None],(state[0],)+tail
