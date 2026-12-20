"""REFRAIN. One or four competitive reads of the same 32 stored current patterns.

An extension of RIVET, preserving its recurrent deposits and response. The
extra owner bank uses GLINT's rolling write. No list of tokens, external
reader, hidden teacher inputs, decoding constraint or plot is available.
The bank carries a reversible token code. Count its capacity accordingly.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from book_cell import VOCAB, norm
from book_rivet import Rivet
from book_glint import Glint


class Refrain(Rivet):
    slots=32
    key_width=64
    echo_width=96
    lag_width=32
    lines=key_width+echo_width+lag_width
    eligible=Glint.eligible
    write=Glint.write

    def __init__(self,size="large",fast=True,cycles=1):
        super().__init__(size,fast)
        if cycles not in (1,4):
            raise ValueError("cycles")
        self.cycles=cycles
        self.silent=False
        self.fan=nn.Linear(2*self.d,self.key_width,bias=False)
        self.probe=nn.Linear(self.d,self.key_width,bias=False)
        self.intensity=nn.Linear(self.d,2,bias=False)
        self.spread=nn.Linear(self.echo_width,self.d,bias=False)
        rng=torch.Generator().manual_seed(691053)
        grid=torch.randint(2,(VOCAB,self.echo_width),generator=rng).float()*2.-1.
        grid[:8].zero_()
        # Share the 32 delay leads across the same word with and without
        # initial whitespace. Remaining leads distinguish those contacts.
        ids=torch.minimum(torch.arange(VOCAB),self.related)
        grid[:,:self.lag_width]=grid[ids,:self.lag_width]
        self.register_buffer("grid",grid,persistent=False)
        self.register_buffer("both",torch.cat((grid,grid[self.related]),-1),persistent=False)
        nn.init.zeros_(self.intensity.weight)
        nn.init.zeros_(self.spread.weight)

    def initial(self,n):
        z=self.embedding.weight.new_zeros
        return super().initial(n)+((z(n,self.slots*self.lines),z(n,self.lag_width)),)

    def read(self,v,panel,code,active):
        key,lag,value=panel.split((self.key_width,self.lag_width,self.echo_width),-1)
        K=norm(key)
        trigger=norm(torch.tanh(self.probe(v).float()))
        address=trigger
        follow=torch.bmm(code,lag.transpose(1,2)).float()/self.lag_width
        for cycle in range(self.cycles):
            base=torch.bmm(address,K.transpose(1,2)).float()/math.sqrt(self.key_width)
            score=12.*torch.tanh((base+4.*follow)/12.)
            g=F.softplus(1.25*score-3.).square()*active
            fraction=g/(1.+g.sum(-1,keepdim=True))
            if cycle+1<self.cycles:
                # Selected contexts bias the next read toward overlapping
                # addresses. All slots still compete with the fixed shunt.
                voltage=torch.bmm(fraction,K).float()
                address=norm(trigger+.40*voltage)
        return torch.bmm(fraction,value).float()

    def circuit(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        reset=tokens.eq(0).unsqueeze(-1)
        stimulus=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            stimulus=stimulus+current
        x=stimulus
        states=[]
        for i,(layer,pair) in enumerate(zip(self.layers,previous[:-2],strict=True)):
            if i==2:
                v=norm(x)
                memory,trigger,tail=self.deposit(v,pair[1],stimulus,tokens,previous[-2])
                panel,code,active,stored=self.write(tokens,v,pair[1],previous[-1],previous[-2][1])
            if i==self.depth-1:
                v=norm(x)
                q=trigger+torch.tanh(self.address(v).float())
                q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+.25)
                n,t=tokens.shape
                echo=(memory.view(n,t,self.rows,self.width)*q.unsqueeze(-1)).sum(-2)
                echo=echo*torch.rsqrt(self.support+echo.square().mean(-1,keepdim=True))
                echo=F.pad(echo,(0,self.d-self.width))
                feed,out=torch.tanh(self.couple(v).float()).chunk(2,-1)
                light=self.read(v,panel,code,active)
                if self.silent:
                    light=torch.zeros_like(light)
                x=x+feed*echo+self.spread(light).float()
            x,pair=layer(x,pair,reset)
            states.append(pair)
        return norm(x)+3.*out*echo,tuple(states)+(tail,stored),light

    def sense(self,tokens,previous=None,current=None):
        voltage,state,_=self.circuit(tokens,previous,current)
        return voltage,state

    def forward(self,tokens,previous=None,current=None):
        v,state,light=self.circuit(tokens,previous,current)
        same,twin=torch.tanh(self.intensity(v).float()).chunk(2,-1)
        direct=F.linear(v,self.embedding.weight)
        mixed=torch.cat((same*light,twin*light),-1)
        delta=F.linear(mixed,self.both)*(18./self.echo_width)
        return direct+delta,state


def transplant(net,prior):
    if type(prior) is not Rivet or type(net) is not Refrain or net.d!=prior.d or not prior.retain:
        raise ValueError("parent")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    if extra or set(missing)!={"fan.weight","probe.weight","intensity.weight","spread.weight"}:
        raise ValueError("unexpected transfer")
    for layer in (net.intensity,net.spread):
        if layer.weight.count_nonzero().item():
            raise ValueError("non-neutral port")
