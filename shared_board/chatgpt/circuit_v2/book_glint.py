"""GLINT. Bounded coincidence contacts within the timed circuit.

A speech contact leaves a distributed code, a trace of the preceding drive
and a context voltage. A single bank holds the last 64 such events. The
reader has no string, tokenizer, absolute story time or mode input. The
code is deliberately discriminative, and in principle decodable, so count
the whole bank as lexical memory. HAZE has identical parameters and state.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from book_cell import Rail,VOCAB,norm
from book_cadenza import Cadenza
from book_pledge import speakers


class Glint(Cadenza):
    slots=64
    key_width=64
    echo_width=128
    lag_width=32

    def __init__(self,size="medium",fast=True,selective=True):
        super().__init__(size,fast,timed=True)
        self.selective=selective
        self.fan=nn.Linear(2*self.d,self.key_width,bias=False)
        self.probe=nn.Linear(self.d,self.key_width,bias=False)
        self.intensity=nn.Linear(self.d,2,bias=False)
        self.spread=nn.Linear(self.echo_width,self.d,bias=False)
        # Fixed equal-length signed codes. The related contact has the same
        # letters, with the other initial-space convention where one exists.
        rng=torch.Generator(device="cpu").manual_seed(830043)
        grid=2.*torch.randint(2,(VOCAB,self.echo_width),generator=rng).float()-1.
        grid[:8].zero_()
        self.register_buffer("grid",grid,persistent=False)
        self.register_buffer("cousin",grid[self.related],persistent=False)
        nn.init.zeros_(self.intensity.weight)
        nn.init.zeros_(self.spread.weight)

    @property
    def lines(self):
        return self.key_width+self.echo_width+self.lag_width

    def initial(self,n):
        z=self.embedding.weight.new_zeros
        return super().initial(n)+((z(n,self.slots*self.lines),z(n,self.lag_width)),)

    def eligible(self,tokens,listener):
        return (speakers(tokens,listener)>0.)&(tokens>=8)

    def write(self,tokens,v,delayed,last,listener):
        n,t=tokens.shape
        k=self.slots
        bank,lag=last
        fire=self.eligible(tokens,listener)
        prev=bank.view(n,k,self.lines)
        prior=torch.cat((delayed[:,None],v[:,:-1]),1)
        key=torch.tanh(self.fan(torch.cat((prior,v),-1)).float())
        value=self.grid[tokens]
        code=value[...,:self.lag_width]
        cause=torch.cat((lag[:,None],code[:,:-1]),1)
        pulse=torch.cat((key,cause,value),-1)
        # Vectorise a rolling physical bank. Ranks and masks exist for this
        # batched evaluation only. At one tick just one row can be replaced.
        rows=torch.cat((prev,pulse),1)
        old=torch.arange(1,k+1,device=tokens.device)[None,:].expand(n,-1)
        rank=torch.cat((old,k+fire.long().cumsum(1)),1)
        when=torch.arange(k+t,device=tokens.device)
        start=((tokens==0).long()*(when[k:]+1)).cummax(1).values
        age=rank[:,k:,None]-rank[:,None,:]
        live=torch.cat((prev.ne(0.).any(-1),fire),1)
        match=(when[None,:]<=when[k:,None])&(when>=start[:,:,None])
        mask=live[:,None,:]&match&(age<k)
        idx=torch.searchsorted(rank.contiguous(),(rank[:,-1:]-k+old).contiguous())
        held=rows.gather(1,idx[:,:,None].expand(-1,-1,self.lines))
        stored=held.masked_fill((idx<start[:,-1:])[:,:,None],0.).flatten(1)
        return rows,code,mask,(stored,code[:,-1].contiguous())

    def read(self,voltage,rows,now,mask):
        key,lag,code=rows.split((self.key_width,self.lag_width,self.echo_width),-1)
        address=norm(torch.tanh(self.probe(voltage).float()))
        s=torch.bmm(address,norm(key).transpose(1,2)).float()/math.sqrt(self.key_width)
        follow=torch.bmm(now,lag.transpose(1,2)).float()/self.lag_width
        score=12.*torch.tanh((s+3.5*follow)/12.)
        if not self.selective:
            score=score.masked_fill(~mask,0.).sum(-1,keepdim=True)/mask.sum(-1,keepdim=True).clamp_min(1)
        conductance=F.softplus(1.25*score-3.5).square()*mask
        fraction=conductance/(1.+conductance.sum(-1,keepdim=True))
        return torch.bmm(fraction,code).float()

    def circuit(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        reset=tokens.eq(0).unsqueeze(-1)
        stimulus=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            stimulus=stimulus+current
        x=stimulus
        states=[]
        for i,(layer,pair) in enumerate(zip(self.layers,previous[:-3],strict=True)):
            if i==2:
                v=norm(x)
                charge,trigger,tail=self.deposit(v,pair[1],stimulus,tokens,previous[-3])
                rows,now,mask,trace=self.write(tokens,v,pair[1],previous[-1],previous[-3][1])
            if i==self.depth//2:
                change,phase=self.response(tokens,norm(x),previous[-2])
                x=x+change
            if i==self.depth-1:
                v=norm(x)
                q=trigger+torch.tanh(self.address(v).float())
                q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+.25)
                n,t=tokens.shape
                echo=(charge.view(n,t,self.rows,self.width)*q.unsqueeze(-1)).sum(-2)
                echo=echo*torch.rsqrt(self.support+echo.square().mean(-1,keepdim=True))
                echo=F.pad(echo,(0,self.d-self.width))
                feed,out=torch.tanh(self.couple(v).float()).chunk(2,-1)
                light=self.read(v,rows,now,mask)
                x=x+feed*echo+self.spread(light).float()
            x,pair=layer(x,pair,reset)
            states.append(pair)
        return norm(x)+3.*out*echo,tuple(states)+(tail,phase,trace),light

    def sense(self,tokens,previous=None,current=None):
        voltage,state,_=self.circuit(tokens,previous,current)
        return voltage,state

    def forward(self,tokens,previous=None,current=None):
        voltage,state,_=self.observe(tokens,previous,current)
        return voltage,state

    def observe(self,tokens,previous=None,current=None):
        v,state,light=self.circuit(tokens,previous,current)
        own,alt=torch.tanh(self.intensity(v).float()).chunk(2,-1)
        direct=F.linear(v,self.embedding.weight)
        # A current on named output contacts, never an injected word.
        # Both couplings start at zero, including their hidden return.
        mixed=torch.cat((own*light,alt*light),-1)
        basis=torch.cat((self.grid,self.cousin),-1)
        change=F.linear(mixed,basis)*(20./self.echo_width)
        return direct+change,state,light


def transplant(net,prior):
    if type(prior) is not Rail or type(net) is not Glint or net.d!=prior.d:
        raise ValueError("parent")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    expected={"contacts.weight","address.weight","rate.weight","slow","couple.weight",
              "access.weight","imprint.weight","returning.weight","fan.weight",
              "probe.weight","intensity.weight","spread.weight"}
    if extra or set(missing)!=expected:
        raise ValueError("unexpected transfer")
    for layer in (net.couple,net.returning,net.spread,net.intensity):
        if layer.weight.count_nonzero().item():
            raise ValueError("non-neutral port")
