"""One output-intent sample, sustained for a reply in the same link circuit.

There is no length, desired word, action, answer class or question ID in the
interface. STANZA supplies a constant current after the first reply contact.
CADENZA integrates that same current on multiple time scales. A tick here
means a generated subword. It is distinct from milliseconds of motor time.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from book_cell import Rail,norm
from book_rivet import Rivet
from book_scan import scan


class Cadenza(Rivet):
    plans=128
    timers=32

    def __init__(self,size="small",fast=True,timed=True):
        super().__init__(size,fast,retain=True)
        self.timed=timed
        self.imprint=nn.Linear(self.d,self.plans,bias=False)
        self.access=nn.Linear(self.d,self.plans+self.timers,bias=False)
        self.returning=nn.Linear(self.plans+self.timers,self.d,bias=False)
        nn.init.zeros_(self.returning.weight)
        time=torch.exp(torch.linspace(math.log(2.),math.log(5000.),self.timers))
        self.register_buffer("retention",torch.exp(-1./time),persistent=False)

    def initial(self,n):
        w=self.embedding.weight
        return super().initial(n)+((w.new_zeros(n,self.plans),w.new_zeros(n,self.timers),
                                    w.new_zeros(n,1)),)

    def response(self,tokens,voltage,last):
        plan,clocks,speaker=last
        # Speaker contact 2 announces the start of every reply. Reset, turn
        # end and incoming questions all disconnect the reply circuit.
        n,t=tokens.shape
        pulse=tokens.eq(2)
        boundary=tokens.lt(4)
        index=torch.arange(1,t+1,device=tokens.device)
        most_recent=(index*boundary.long()).cummax(1).values
        speaking=torch.cat((speaker,pulse.float()),1).gather(1,most_recent)
        active=((speaking>0.)&(tokens>=8))[:,:,None]
        keep=active.float().expand(-1,-1,self.plans)
        impulse=torch.tanh(self.imprint(voltage).float())*pulse[:,:,None]
        carry=scan(keep,impulse,plan,self.fast)
        decay=self.retention*float(self.timed)
        age=scan(active*decay,active*(1.-decay),clocks,self.fast)
        gates=torch.sigmoid(self.access(voltage).float())
        values=torch.cat((carry,age),-1)
        extra=self.returning(values*gates).float()
        return extra,(carry[:,-1].contiguous(),age[:,-1].contiguous(),speaking[:,-1:].contiguous())

    def sense(self,tokens,previous=None,current=None):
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
                charge,trigger,tail=self.deposit(norm(x),pair[1],stimulus,tokens,previous[-2])
            if i==self.depth//2:
                change,phase=self.response(tokens,norm(x),previous[-1])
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
                x=x+feed*echo
            x,pair=layer(x,pair,reset)
            states.append(pair)
        return norm(x)+3.*out*echo,tuple(states)+(tail,phase)


def transplant(net,prior):
    if type(prior) is not Rail or type(net) is not Cadenza or net.d!=prior.d:
        raise ValueError("parent")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    expected={"contacts.weight","address.weight","rate.weight","slow","couple.weight",
              "access.weight","imprint.weight","returning.weight"}
    if extra or set(missing)!=expected:
        raise ValueError("unexpected transfer")
    if net.couple.weight.count_nonzero().item() or net.returning.weight.count_nonzero().item():
        raise ValueError("non-neutral port")
