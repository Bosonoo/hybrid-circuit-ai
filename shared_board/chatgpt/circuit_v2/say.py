"""Bounded word-driven currents at the same physical key transition.

The old fixed word-pair binding, printed scanner, prior feedback and hue
response are unchanged. The episode, action labels and phrases are absent.
"""
import torch
from torch import nn
import torch.nn.functional as F

from core import VOCAB
from independent import Independent
from page import current
from recital import FIELDS,Talk,TRACE,transmit


EDGE=32
PORTS=TRACE+EDGE+1
CONFIRM=.98


def send(model,r,symbol,read):
    sign=symbol @ model.spelling_signs
    letter=(symbol @ model.spelling_active)>.5
    previous=r.past>.5
    end=read&~letter
    closing=end&previous
    word=torch.where(previous,torch.roll(r.word,37,1),1.)*sign
    measured=model.recognise(F.normalize(r.word,dim=1))
    colour=measured[:,:1]>.8
    noun=((measured[:,8:12]-.8)*6.).clamp(0.,1.)
    shape=noun.amax(1,keepdim=True)>.5
    pigment=torch.cat((colour,measured[:,1:4]),1)
    token=torch.where(colour,model.turn_roles[0],
                      torch.where(shape,model.turn_roles[1],r.word[:,:TRACE]))
    stimulus=sign[:,:TRACE]+torch.where(previous,token,0.)
    line=.99*torch.roll(r.line,9,1)+.01*stimulus
    drive=torch.cat((torch.where(previous,token,0.),sign[:,:EDGE],previous.float()),1)
    return drive,end,r._replace(word=transmit(r.word,word,read&letter),
            past=transmit(r.past,letter.float(),read),
            line=transmit(r.line,line,end),
            pigment=transmit(r.pigment,pigment,closing&colour),
            noun=transmit(r.noun,noun,closing&shape))


class Sentence(nn.Module):
    units=TRACE

    def __init__(self):
        super().__init__()
        self.inlet=nn.Linear(PORTS+self.units,2*self.units)
        self.outlet=nn.Linear(self.units,5)

    def forward(self,stimulus,voltage):
        high,low=F.softplus(self.inlet(torch.cat((stimulus,voltage),1))).chunk(2,1)
        rate=high+low+1.e-5
        equilibrium=(high-low)/rate
        return voltage+(equilibrium-voltage)*(-torch.expm1(-rate))

    def selection(self,v):
        return self.outlet(v).softmax(-1)[:,:4]>=CONFIRM


class Say(Independent):
    def __init__(self,seed):
        super().__init__(seed)
        self.sentence=Sentence()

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
        groups=self.sentence.selection(r.line)
        question,yes,no,report=groups.split(1,1)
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
