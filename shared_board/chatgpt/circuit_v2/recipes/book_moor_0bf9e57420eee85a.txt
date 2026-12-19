"""Competing persistent conductances for lexical stimulation.

SKIFF and HULL retain recent deposits, with 64 or 192 rows. MOOR uses
exactly 64 rows and selects surviving links by bounded input strength with
linear leakage on subsequent *incoming* contacts. The same learned strength
contributes to the electrical read in all three. The hard retention decision
is not differentiated. Each row holds two scores, contextual and predecessor
activity and a distributed signed stimulus. No history of symbols is saved.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from book_cell import Rail,norm
from book_glint import Glint
from book_pledge import speakers


class Moor(Glint):
    def __init__(self,size="small",fast=True,kind="moor"):
        if kind not in ("skiff","hull","moor"):
            raise ValueError("retention rule")
        self.slots=192 if kind=="hull" else 64
        self.competition=kind=="moor"
        super().__init__(size,fast,selective=True)
        self.importance=nn.Linear(self.d*2,1,bias=False)
        nn.init.normal_(self.importance.weight,std=.22/math.sqrt(2*self.d))

    @property
    def lines(self):
        return super().lines+2

    def survive(self,priorities,live,incoming,reset):
        # All previous rows are in chronological order. A scalar that decays
        # by the same amount in all live rows never changes their order.
        # Consequently a discarded row cannot later be required. Rank once
        # per causal prefix of the training chunk, or once per deployed tick.
        n,t=incoming.shape
        k=self.slots
        ordered=torch.arange(k+t,device=incoming.device)
        current=ordered[k:]
        start=((current+1)*reset.long()).cummax(1).values
        active=(ordered<=current[:,None])[None]&live[:,None,:]&(ordered>=start[:,:,None])
        increments=incoming.to(torch.int32).cumsum(1,dtype=torch.int32)
        with torch.no_grad():
            # Scores are used only for the non-differentiable switch.
            # Resolve equal voltages with a preference for newer contacts.
            # Integer comparisons avoid repeatedly rounding away the decay.
            offset=(increments<<5)
            ticks=(priorities*1024.).round().int()
            potential=torch.cat((ticks[:,:k],ticks[:,k:]+offset),1)
            rank=ordered.int().expand(n,-1)
            if self.competition:
                rank=potential*(k+t)+rank
            ranked=rank[:,None,:].masked_fill(~active,torch.iinfo(torch.int32).min)
            threshold=ranked.topk(k,dim=-1,sorted=False).values.amin(-1,keepdim=True)
            mask=active&(ranked>=threshold)
            # Store the k most recent indices among those selected. Invalid
            # leading rows are all zero, never gathered as information.
            last=ordered.int().expand(n,-1).masked_fill(~mask[:,-1],-1)
            ids=last.topk(k,dim=-1,sorted=True).values.flip(1).long()
            safe=ids.clamp_min(0)
            strength=(potential.gather(1,safe)-offset[:,-1:]).float()/1024.
        return mask,safe,ids<0,strength

    def write(self,tokens,v,delayed,last,listener):
        n,t=tokens.shape
        k=self.slots
        saved,lag=last
        prior=saved.view(n,k,self.lines)
        fire=(speakers(tokens,listener)>0.)&(tokens>=8)
        drive=torch.cat((delayed[:,None],v[:,:-1]),1)
        joint=torch.cat((drive,v),-1)
        key=torch.tanh(self.fan(joint).float())
        value=self.grid[tokens]
        now=value[...,:self.lag_width]
        cause=torch.cat((lag[:,None],now[:,:-1]),1)
        raw=6.*torch.tanh(self.importance(joint).float()/6.)
        # The free, unquantized value contributes to reading and receives
        # gradients. Only the ordering switch uses the rounded current.
        pulse=torch.cat((key,cause,value,raw,raw.detach()),-1)
        stack=torch.cat((prior,pulse),1)
        live=torch.cat((prior[:,:,:self.key_width+self.lag_width+self.echo_width].ne(0.).any(-1),fire),1)
        mask,selection,empty,potential=self.survive(stack[:,:,-1],live,fire,tokens.eq(0))
        chosen=stack.gather(1,selection.unsqueeze(-1).expand(-1,-1,self.lines))
        charged=torch.cat((chosen[:,:,:-1],potential[:,:,None]),-1)
        bank=charged.masked_fill(empty[:,:,None],0.).flatten(1)
        return stack,now,mask,(bank,now[:,-1].contiguous())

    def read(self,voltage,rows,now,mask):
        key,lag,code,salience,_=rows.split((self.key_width,self.lag_width,self.echo_width,1,1),-1)
        address=norm(torch.tanh(self.probe(voltage).float()))
        match=torch.bmm(address,norm(key).transpose(1,2)).float()/math.sqrt(self.key_width)
        follow=torch.bmm(now,lag.transpose(1,2)).float()/self.lag_width
        s=12.*torch.tanh((match+3.5*follow+salience.transpose(1,2))/12.)
        conductance=F.softplus(1.25*s-3.5).square()*mask
        return torch.bmm(conductance/(1.+conductance.sum(-1,keepdim=True)),code).float()


def transplant(net,prior):
    if not isinstance(net,Moor) or type(prior) is not Rail or net.d!=prior.d:
        raise ValueError("incompatible initial state")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    expected={"contacts.weight","address.weight","rate.weight","slow","couple.weight",
              "access.weight","imprint.weight","returning.weight","fan.weight",
              "probe.weight","intensity.weight","spread.weight","importance.weight"}
    if extra or set(missing)!=expected:
        raise ValueError("unexpected inherited keys")
    for layer in (net.couple,net.returning,net.spread,net.intensity):
        if layer.weight.count_nonzero().item():
            raise ValueError("non-neutral port")
