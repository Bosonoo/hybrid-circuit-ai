"""R3X. Transmit fractions of one packet and let a new event add to it."""
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail import (Propagation,Packet,Pulse,Readout,Panels,beat,think,connect,base_model,
                   HOME,OUT,checksum)
from region import Listener,SIZES,WIDTH,TOKENS,EMB,Unit
from overlap_world import words,render

CODE="R3X"
TAGS=tuple(a+"PE"+s for s in "123" for a in "CG")
BANDS=24


class ListenerX(Listener):
    """Four pooled drives, three relative to the proposed pair, one global."""
    def __init__(self,family):
        nn.Module.__init__(self)
        w,h=SIZES[family]
        self.letter=nn.Embedding(32,EMB,padding_idx=0)
        self.token=Unit(family,WIDTH*EMB,w)
        self.soma=nn.Linear(w,1)
        digits=32**torch.arange(WIDTH)
        tokens=torch.tensor([render(k)[1][0].tolist() for k in words()])
        known=(tokens*digits).sum(-1).sort().values
        assert known.min()>0 and known.unique().numel()==len(known)
        self.register_buffer("known",torch.cat((known,torch.tensor([2**61]))))
        self.register_buffer("digits",digits)
        self.register_buffer("upper",torch.ones(TOKENS,TOKENS,dtype=torch.bool).triu(1))
        self.words=nn.Embedding(len(known)+1,BANDS,padding_idx=0)
        self.combine=Unit(family,4*BANDS,h)
        self.out=nn.Linear(h,4)
        self.rate=nn.Parameter(torch.tensor(3.))
        self.power=nn.Parameter(torch.tensor(-.65))
        self.threshold=nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,1))
        with torch.no_grad():
            self.words.weight.mul_(.35)
            self.out.bias.copy_(torch.tensor([.65,.35,0.,-.5]))
            self.threshold[-1].bias.fill_(.5)

    def forward(self,ids):
        valid=ids[...,0]!=0
        h=self.token(self.letter(ids).tanh().flatten(-2))
        s=self.soma(h).squeeze(-1)
        mask=valid[...,None,:]&valid[...,None]&self.upper
        score=2.*(s[...,None,:]+s[...,None])
        p=score.masked_fill(~mask,-1.e4).flatten(-2).softmax(-1).view_as(score)*mask
        left,right=p.sum(-1),p.sum(-2)
        above=left.sum(-1,keepdim=True)-left.cumsum(-1)
        below=right.cumsum(-1)-right
        mid=1.-above-below-left-right
        # Even a two-word command can modulate the new pulse. No manual
        # indicator of which lines, operands or verbs should be effective.
        ramps=torch.stack((above,mid,below,valid.float()),-2)
        # Do not force every line to write a pair. A candidate's
        # involvement is also a learned analog permission to transmit.
        availability=(2.*s).sigmoid()*valid
        active=(left*availability).sum(-1)*(right*availability).sum(-1)
        x=(ramps @ ((1.-availability[...,None])*self.exposure(ids))).tanh()
        signal=self.out(self.combine(x.flatten(-2)))
        sense,write,side,enter=(2.*signal).sigmoid().unbind(-1)
        g=side[...,None,None]
        return g*p+(1-g)*p.transpose(-1,-2),sense,write*active,enter

    def compete(self,v,occupied):
        # Mutual inhibition at the read, with no effect on the underlying
        # traveling signal. A low-confidence read can pick the fourth output.
        evidence=v*occupied
        a,b=evidence.topk(2,-1).values.unbind(-1)
        stats=torch.stack((a,b,evidence.sum(-1),v.sum(-1)),-1).mean(1)
        reject=self.threshold(stats*2-1.).sigmoid()
        sharp=1.+7.*self.power.sigmoid()
        q=v.clamp_min(1.e-9).pow(sharp)
        return q/q.sum(-1,keepdim=True).clamp_min(1.e-12),reject


class Overlap(Propagation):
    def observe(self,packet,state=None,delay=None):
        tail,words,pixels=packet
        b,t=tail.shape[:2]
        with torch.no_grad():
            signals=self.body.signals(Panels(tail.long(),pixels,tail.new_ones(b,t)))
            speech,light=self.body.eligibility(signals)
            address=self.terminals(words.long())
        pairs,sense,write,injection=self.control(words.long())
        st=self.initial(b) if state is None else state
        rate=self.control.rate.sigmoid().expand(b,1,1)
        for i in range(t):
            key,value=signals.key[:,i],signals.value[:,i]
            h,l=speech[:,i],light[:,i]
            sensory=st.sensory
            active=h*l+h*(1-l)*sensory.eligible_visual+l*(1-h)*sensory.eligible_word
            level=((active.mean(1)-.35)*8.).clamp(0.,1.)*sense[:,i]
            incoming=self.body.update(sensory,key,value,h,l)
            links=torch.lerp(sensory.links,incoming.links,level[:,None,None,None])
            e=sense[:,i,None]
            sensory=incoming._replace(links=links,eligible_word=e*incoming.eligible_word,
                                      eligible_visual=e*incoming.eligible_visual)
            w=connect(st.conductance,address[:,i],pairs[:,i],write[:,i])
            q=torch.lerp(st.charge,key,injection[:,i,None,None])
            st=Pulse(sensory,w,q,rate,signals.objects[:,i])
            if delay is not None and i==t-3:
                # Vectorized equivalent of waiting either zero or one silent
                # step in the training course. No delay tensor enters a unit.
                v=torch.where(delay[:,None,None].bool(),beat(st).charge,q)
                st=st._replace(charge=v)
        return st

    def output(self,st):
        x,rival=self.control.compete(st.charge,st.sensory.links[...,-1])
        v=(x.unsqueeze(-2) @ st.sensory.links).squeeze(-2)
        image=v[...,:16].flatten(-2)
        sim=(F.normalize(image,dim=-1,eps=1.e-5)[:,None] *
             F.normalize(st.image,dim=-1,eps=1.e-5)).sum(-1)
        strength=v[...,-1].mean(1,keepdim=True)
        temp=self.body.temperature.clamp(1.,4.).exp()
        point=temp*torch.cat((sim*strength,rival),-1)
        spell=self.body.read_letters(v[...,16:23].flatten(-2)).unflatten(-1,(3,32))
        pen=self.body.plan(image).unflatten(-1,(6,6))
        return Readout(point,spell,pen)

    def lesson(self,packet,delay):
        return self.output(think(self.observe(packet,delay=delay),2))


def create(tag,device,train=False,code=CODE,controller=ListenerX,architecture=Overlap):
    assert tag in TAGS
    with torch.no_grad():
        body=base_model(tag,"cpu","D").to(device)
    torch.manual_seed(395143+int(tag[-1]))
    gate=controller(tag[0]).to(device)
    if not train:
        result=json.loads((OUT/code/(tag+"_fit.json")).read_text())
        gate.load_state_dict(torch.load(HOME/code/(tag+".pt"),weights_only=True,map_location=device))
        assert checksum(gate)==result["model"] and checksum(body)==result["body"]
    return architecture(body,gate).train(train)
