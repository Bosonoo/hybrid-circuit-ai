"""R3T. A directed changing conductance and an internal pulse.

The visual and lexical address populations are the frozen R3A D model.
An incoming utterance may change the visual features or bind two existing
terminals. A silent step moves a bounded charge but has no write path.
"""
from collections import namedtuple
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from exchange import H, ROW, Packet, Controller, Workshop, base_model
from gesture_train import HOME, OUT, checksum
from gesture_world import Panels
from gesture_model import Readout

CODE = "R3T"
Pulse = namedtuple("Pulse", "sensory conductance charge rate image")


class Sender(Controller):
    """Shared token responses for occupancy, direction and permission.

    The fifth drive modulates transmission speed through a separate
    saturating current. There is no input of an ordinal or task flag.
    """
    def forward(self, words):
        on = words[...,0]!=0
        response = self.token(self.letter(words).tanh().flatten(-2))
        pool = self.pool(response)
        score = pool[...,0]
        valid = on.unsqueeze(-1) & on.unsqueeze(-2) & self.upper
        pair = (score.unsqueeze(-1)+score.unsqueeze(-2))*2.
        weights = pair.masked_fill(~valid,-1.e4).flatten(-2).softmax(-1).view_as(pair)
        mass = weights*valid
        collect = pool[...,1:].transpose(-1,-2).masked_fill(~on.unsqueeze(-2),-1.e4).softmax(-1)
        signal = self.hear((collect @ response).flatten(-2))
        sense,write,direction,speed,bias = self.drive(signal).unbind(-1)
        gain=2. if self.training else 4.
        to_right=(direction*gain).sigmoid()[...,None,None]
        send=mass*to_right+mass.transpose(-1,-2)*(1.-to_right)
        # The gain above one at initialization helps the first pulse
        # move some distance even before the detector has learned.
        pace=(1.+gain*(speed+.5*bias.tanh())).sigmoid()
        return send,(sense*gain).sigmoid(),(write*gain).sigmoid(),pace


def connect(old,addresses,proposal,write):
    # Matrices below are probability masses over word pairs / terminals.
    # Multiple words may coincide. Their mass still sums to at most one.
    source=addresses.transpose(-1,-2)
    w=proposal[:,None]*write[:,None,None,None]
    replace=source @ w.sum(-1,keepdim=True)
    added=source @ (w @ addresses)
    return old*(1.-replace).clamp_min(0.) + added


def beat(st):
    # The incoming mass follows transmissive edges. Where the outgoing
    # row is empty the entire charge stays. Equivalent to a convex mix
    # of retention and one step of a directed stochastic kernel.
    v=st.charge
    w=st.conductance
    drift=(v.unsqueeze(-2) @ w).squeeze(-2)-v*w.sum(-1)
    charge=(v+st.rate*drift).clamp(0.,1.)
    return st._replace(charge=charge)


def think(st,ticks):
    for _ in range(ticks):
        st=beat(st)
    return st


class Propagation(Workshop):
    def initial(self,b):
        sensory=self.body.initial(b)
        z=sensory.links.new_zeros
        return Pulse(sensory,z(b,H,ROW,ROW),z(b,H,ROW),z(b,1,1),z(b,3,H*16))

    def observe(self,packet,state=None):
        tail,words,pixels=packet
        b,t=tail.shape[:2]
        with torch.no_grad():
            signals=self.body.signals(Panels(tail.long(),pixels,tail.new_ones(b,t)))
            speech,light=self.body.eligibility(signals)
            address=self.terminals(words.long())
        pairs,sense,write,pace=self.control(words.long())
        current=self.initial(b) if state is None else state
        sensory,w=current.sensory,current.conductance
        for i in range(t):
            key, value = signals.key[:,i],signals.value[:,i]
            h,l = speech[:,i],light[:,i]
            # Only the same visual activity as R3BR can teach the eye.
            combined=h*l+h*(1-l)*sensory.eligible_visual+l*(1-h)*sensory.eligible_word
            level=((combined.mean(1)-.35)*8.).clamp(0.,1.)*sense[:,i]
            incoming=self.body.update(sensory,key,value,h,l)
            links=torch.lerp(sensory.links,incoming.links,level[:,None,None,None])
            e=sense[:,i,None]
            sensory=incoming._replace(links=links,eligible_word=e*incoming.eligible_word,
                                      eligible_visual=e*incoming.eligible_visual)
            w=connect(w,address[:,i],pairs[:,i],write[:,i])
        # A new event launches the same unit pulse in each head. The
        # existing visual receptor uses the last three letters before
        # the punctuation. Silent steps leave both banks untouched.
        return Pulse(sensory,w,signals.key[:,-1],pace[:,-1,None,None],signals.objects[:,-1])

    def output(self,st):
        v=(st.charge.unsqueeze(-2) @ st.sensory.links).squeeze(-2)
        image=v[...,:16].flatten(-2)
        sim=(F.normalize(image,dim=-1,eps=1.e-5)[:,None] *
             F.normalize(st.image,dim=-1,eps=1.e-5)).sum(-1)
        strength=v[...,-1].mean(1,keepdim=True)
        temp=self.body.temperature.clamp(1.,4.).exp()
        point=temp*torch.cat((sim*strength,self.body.unknown.expand_as(strength)),-1)
        spell=self.body.read_letters(v[...,16:23].flatten(-2)).unflatten(-1,(3,32))
        pen=self.body.plan(image).unflatten(-1,(6,6))
        return Readout(point,spell,pen)

    def forward(self,packet,state=None,ticks=2):
        st=think(self.observe(packet,state),ticks)
        return self.output(st),st


def create(tag,device,train=False,code=CODE):
    with torch.no_grad():
        body=base_model(tag,"cpu","D").to(device)
    torch.manual_seed(512477+int(tag[-1]))
    unit=Sender(tag[0]).to(device)
    if not train:
        result=json.loads((OUT/code/(tag+"_fit.json")).read_text())
        unit.load_state_dict(torch.load(HOME/code/(tag+".pt"),weights_only=True,map_location=device))
        assert checksum(unit)==result["model"] and checksum(body)==result["body"]
    return Propagation(body,unit).train(train)
