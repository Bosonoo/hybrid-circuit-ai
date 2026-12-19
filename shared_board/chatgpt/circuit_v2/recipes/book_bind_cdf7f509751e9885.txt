"""V2BIND. A row is excited by a delayed stimulus and its local context.

All durable state is returned. The batched version uses the causal ranks of
write pulses to avoid copying the whole bank for each training position.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from book_cell import Rail,norm
from book_pledge import speakers


class Bind(Rail):
    slots=32
    context=64
    width=128

    def __init__(self,size="small",fast=True,selective=True):
        super().__init__(size,fast)
        self.selective=selective
        self.contact=nn.Linear(self.d*3,self.context,bias=False)
        self.probe=nn.Linear(self.d,self.context,bias=False)
        self.via=nn.Linear(self.width,self.d,bias=False)
        self.coupling=nn.Linear(self.d,1,bias=False)
        for layer in (self.contact,self.probe):
            nn.init.normal_(layer.weight,std=.70/math.sqrt(layer.in_features))
        nn.init.zeros_(self.via.weight)
        nn.init.zeros_(self.coupling.weight)

    def initial(self,n):
        w=self.embedding.weight
        return super().initial(n)+((w.new_zeros(n,self.slots*(self.context+self.width)),
                                    w.new_zeros(n,1),w.new_zeros(n,1)),)

    def contacts(self,tokens,old,drive,stim,prior_context,prior_stim):
        # Trigger only on the beat after a user stimulus. EOS therefore
        # includes the last word, while speech and silence leave rows alone.
        n,t=tokens.shape
        k=self.slots
        bank,owner,charged=old
        prev=bank.view(n,k,-1)
        role=speakers(tokens,owner)
        armed=(role>0.)&(tokens>=8)
        fire=torch.cat((charged>0.,armed[:,:-1]),1)&(tokens!=0)
        prior=torch.cat((prior_context[:,None],drive[:,:-1]),1)
        delayed=torch.cat((prior_stim[:,None],stim[:,:-1]),1)
        key=torch.tanh(self.contact(torch.cat((prior,drive,delayed),-1)).float())
        value=torch.tanh(.62*delayed[...,:self.width])
        pulse=torch.cat((key,value),-1)
        all_rows=torch.cat((prev,pulse),1)
        # Instantaneous time and causal write count are distinct. An event
        # shares the rank of the most recent pulse until a new one arrives.
        old_slots=torch.arange(1,k+1,device=tokens.device)[None,:].expand(n,-1)
        rank=torch.cat((old_slots,k+fire.long().cumsum(1)),1)
        time=torch.arange(k+t,device=tokens.device)
        reset=torch.cummax((tokens==0).long()*(time[k:]+1),1).values
        age=rank[:,k:,None]-rank[:,None,:]
        visible=(time[None,:]<=time[k:,None])&(time>=reset[:,:,None])
        valid=torch.cat((prev.ne(0.).any(-1),fire&pulse.ne(0.).any(-1)),1)
        mask=visible&valid[:,None,:]&(age<k)
        # Only the last k pulses survive. No index, symbol or script is kept.
        last=torch.searchsorted(rank.contiguous(),(rank[:,-1:]-k+old_slots).contiguous())
        remaining=all_rows.gather(1,last[:,:,None].expand(-1,-1,all_rows.size(-1)))
        tail=remaining.masked_fill((last<reset[:,-1:])[:,:,None],0.).flatten(1)
        return all_rows,mask,(tail,role[:,-1:].contiguous(),armed[:,-1:].float().contiguous())

    def response(self,drive,rows,mask):
        # Project coincidence into a positive conductance. A unit shunt
        # provides a true no-current state when there are no active rows.
        address=torch.tanh(self.probe(drive).float())
        key=rows[...,:self.context]
        value=rows[...,self.context:]
        score=torch.bmm(norm(address),norm(key).transpose(1,2)).float()/math.sqrt(self.context)
        if not self.selective:
            score=score.masked_fill(~mask,0.).sum(-1,keepdim=True)/mask.sum(-1,keepdim=True).clamp_min(1)
        g=F.softplus(1.6*score-1.).square()*mask
        ratio=g/(1.+g.sum(-1,keepdim=True))
        return torch.bmm(ratio,value).float()

    def sense(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        reset=tokens.eq(0).unsqueeze(-1)
        x=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            x=x+current
        stim=norm(x)
        states=[]
        for i,(layer,pair) in enumerate(zip(self.layers,previous[:-1],strict=True)):
            if i==2:
                rows,mask,tail=self.contacts(tokens,previous[-1],norm(x),stim,pair[1],previous[0][1])
            if i==self.depth-1:
                v=norm(x)
                echo=self.response(v,rows,mask)
                echo=echo*torch.rsqrt(.025+echo.square().mean(-1,keepdim=True))
                x=x+self.via(echo).float()
                gain=3.*torch.tanh(self.coupling(v).float())
            x,pair=layer(x,pair,reset)
            states.append(pair)
        return norm(x)+F.pad(gain*echo,(0,self.d-self.width)),tuple(states)+(tail,)


def transplant(net,prior):
    if type(prior) is not Rail or type(net) is not Bind or prior.d!=net.d:
        raise ValueError("invalid attachment")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    if set(missing)!={"contact.weight","probe.weight","via.weight","coupling.weight"} or extra:
        raise ValueError("not a neutral addition")
    if net.via.weight.detach().count_nonzero() or net.coupling.weight.detach().count_nonzero():
        raise ValueError("coupled before transfer")
