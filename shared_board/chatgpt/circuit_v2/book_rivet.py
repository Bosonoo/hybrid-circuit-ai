"""RIVET. Co-active contacts write signed conductances for later propagation.

A learned address is derived from a delayed lower cascade current. This is
available already, including on a chunk boundary. A common transition reads
the matrix on every symbol. There is no sequence of prior inputs to consult.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from book_cell import Rail,norm
from book_scan import scan
from book_pledge import speakers
from book_affix import wiring


class Rivet(Rail):
    rows=32
    width=192

    def __init__(self,size="small",fast=True,retain=True):
        super().__init__(size,fast)
        self.fast=fast
        self.retain=retain
        self.register_buffer("related",wiring(True),persistent=False)
        self.contacts=nn.Linear(self.d,self.rows,bias=False)
        self.address=nn.Linear(self.d,self.rows,bias=False)
        self.rate=nn.Linear(self.d,self.rows,bias=False)
        self.slow=nn.Parameter(torch.linspace(-3.,-1.,self.rows))
        self.couple=nn.Linear(self.d,2,bias=False)
        self.register_buffer("support",torch.tensor(.015),persistent=False)
        for linear,scale in [(self.contacts,1.),(self.address,.35),(self.rate,.85)]:
            nn.init.normal_(linear.weight,std=scale/math.sqrt(self.d))
        nn.init.zeros_(self.couple.weight)

    def initial(self,n):
        w=self.embedding.weight
        return super().initial(n)+((w.new_zeros(n,self.rows*self.width),w.new_zeros(n,1)),)

    def deposit(self,drive,old,stim,tokens,bank):
        previous,owner=bank
        user=speakers(tokens,owner)
        allowed=(user>0.)&(tokens>=8)
        trigger=torch.tanh(self.contacts(drive).float())
        prior=torch.cat((old[:,None],drive[:,:-1]),1)
        event=torch.tanh(self.contacts(prior).float())
        alpha=torch.sigmoid(self.rate(drive).float()+self.slow)*allowed[:,:,None]
        # Split each conductance into the nonnegative pair (1 +/- W)/2.
        # W' = (1 - eta |k|) W + eta k V. For a fresh deposition the
        # fixed point is sign(k) V, with |V| <= 1. A silent row holds.
        loss=alpha*event.abs()
        hold=(1.-loss).masked_fill((tokens==0)[:,:,None],0.)*float(self.retain)
        hold=hold.unsqueeze(-1).expand(-1,-1,-1,self.width).flatten(2)
        aligned=self.embedding(self.related[tokens])[...,:self.width]*math.sqrt(self.d)
        value=torch.tanh(.66*norm(stim[...,:self.width]+aligned))
        incoming=((alpha*event).unsqueeze(-1)*value.unsqueeze(-2)).flatten(2)
        memory=scan(hold,incoming,previous,self.fast)
        return memory,trigger,(memory[:,-1].contiguous(),user[:,-1:].contiguous())

    def sense(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        reset=tokens.eq(0).unsqueeze(-1)
        stimulus=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            stimulus=stimulus+current
        x=stimulus
        states=[]
        for i,(layer,pair) in enumerate(zip(self.layers,previous[:-1],strict=True)):
            if i==2:
                charge,trigger,tail=self.deposit(norm(x),pair[1],stimulus,tokens,previous[-1])
            if i==self.depth-1:
                v=norm(x)
                # Query is the sum of present contextual activity and a
                # learnt correction. Both directions of current are legal.
                q=trigger+torch.tanh(self.address(v).float())
                q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+.25)
                n,t=tokens.shape
                echo=(charge.view(n,t,self.rows,self.width)*q.unsqueeze(-1)).sum(-2)
                echo=echo*torch.rsqrt(self.support+echo.square().mean(-1,keepdim=True))
                echo=F.pad(echo,(0,self.d-self.width))
                feed,out=torch.tanh(self.couple(v).float()).chunk(2,-1)
                x=x+feed*echo
            x,pair=layer(x,pair,reset)
            states.append(pair)
        # One current at the last layer's input and one on the lexical rails.
        return norm(x)+3.*out*echo,tuple(states)+(tail,)


def transplant(net,prior):
    if type(prior) is not Rail or type(net) is not Rivet or net.d!=prior.d:
        raise ValueError("parent")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    if extra or set(missing)!={"contacts.weight","address.weight","rate.weight","slow","couple.weight"}:
        raise ValueError("unexpected transfer")
    if net.couple.weight.count_nonzero().item():
        raise ValueError("non-neutral port")
