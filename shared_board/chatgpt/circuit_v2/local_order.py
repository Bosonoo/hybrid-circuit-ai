"""Learn local word transitions with a projection of paired event currents.

There are no strings or word indices in the runtime path. A failed
adjacency suppresses continuation. It cannot cause one.
"""
import torch
from torch import nn
import torch.nn.functional as F

from core import VOCAB
from page import current
from recital import FIELDS,Talk,TRACE,transmit
from say import Say,EDGE,send
from speak_light import NEURONS


SKETCH=NEURONS-2
BASIS=128
PORTS=3*SKETCH
BOUND=.020


def sketch(x):
    return torch.cat((x[...,:SKETCH-EDGE],x[...,TRACE:TRACE+EDGE]),-1)


def connection(a,b):
    return F.normalize(torch.cat((a,b,torch.roll(a,17,-1)*b),-1),dim=-1)


def restrict(groups,buffer):
    return torch.cat((groups[:,:1],groups[:,1:3]&(buffer[:,-2:]<.5),groups[:,3:]),1)


class Continuation(nn.Module):
    def __init__(self):
        super().__init__()
        self.directions=nn.Parameter(torch.zeros(2,BASIS,PORTS),requires_grad=False)

    def discrepancy(self,signal):
        v=signal @ self.directions.flatten(0,1).T
        projection=torch.bmm(v.view(-1,2,BASIS).transpose(0,1),self.directions).transpose(0,1)
        return (signal[:,None,:]-projection).norm(dim=2)

    def forward(self,x,previous):
        a=previous[:,:SKETCH]
        b=sketch(x)
        gap=self.discrepancy(connection(a,b))
        denied=(gap>BOUND)|(previous[:,SKETCH:]>.5)
        return torch.cat((b,denied.float()),1)


class Deliberate(Say):
    def __init__(self,seed):
        super().__init__(seed)
        self.joined=Continuation()

    def discuss(self,st,encoded,read,begin,feedback,back,page):
        wait=st.pause
        r=wait.talk
        in_question=wait.pending>.5
        closing=wait.report>.5
        local=page&(in_question|closing)
        # Clear only the live utterance on page disappearance. The offered
        # spectrum and the decision persist independently of the scanner.
        r=Talk(*(z if k in ("offer","consent") else z*local for k,z in zip(FIELDS,r,strict=True)))
        drive,end,r2=send(self,r,encoded[:,:VOCAB],read&local)
        voltage=self.sentence(drive,r.line)
        r=r2._replace(line=transmit(r.line,voltage,end))
        # The physical feedback population is available while listening.
        # On a response onset the generator below starts with zero charge.
        stored=self.joined(drive,r.voice)
        r=r._replace(voice=transmit(r.voice,stored,end))
        groups=self.sentence.selection(r.line)
        question,yes,no,report=restrict(groups,r.voice).split(1,1)
        # Both noun traces must match. A new question cancels prior assent.
        same=(r.noun*st.arm.features[:,4:]).sum(1,keepdim=True)>.8
        opened=begin&in_question&local
        asking=opened&question&same&(r.pigment[:,:1]>.5)
        telling=begin&closing&local&report&(wait.used[:,:1]>.5)
        choice=(yes.float()-no.float())*(r.offer[:,:1]>.5)
        offer=transmit(r.offer,r.pigment,asking)
        decision=transmit(r.consent,choice,opened)
        mode=transmit(r.mode,torch.cat((asking,telling),1).float(),begin)
        rgb=torch.where(in_question,offer[:,1:],wait.used[:,1:])
        speaking=mode.sum(1,keepdim=True)>.5
        # Onsets initialise the speaking population. Current flows again
        # only after a measured key-down edge from the returned body.
        start=self.voice(0.*r.voice,mode,rgb,0.*back)
        v=transmit(r.voice,start,begin&speaking)
        reply=torch.where(speaking,current(self.voice.outlet(v)),self.zero_rail)
        advanced=self.voice(v,mode,rgb,current(back))
        v=transmit(v,advanced,feedback&speaking)
        r=r._replace(offer=offer,consent=decision,mode=mode,voice=v)
        return local,r,reply
