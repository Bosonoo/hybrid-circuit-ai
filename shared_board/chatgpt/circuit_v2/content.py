"""Learn which completed contacts predict a change in the demonstration.

The only run-time memory added to active use is an unordered charge and
a recent charge in the existing slow tensor. There is one native core call.
No inspection of string names, roles, templates, teacher paths or task IDs.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from agreement import Agreement
from draft import contacts
from duet import Duet,TERMS,features
from page import header
from weave import M,GAIN
from word_contact import D,unpack,identify

START=D+11
END=START+2*M


def code(word):
    return word/(GAIN*math.sqrt(M))


def write(before,word,signal):
    recent,accum=before.split(M,1)
    return torch.cat((recent+signal*(word-recent),accum+signal*word),1)


class Content(Agreement,Duet):
    """Agreement and Duet share Coat and its single continuous transition."""
    def __init__(self,seed):
        super().__init__(seed)
        self.relevance=nn.Linear(M,1,bias=False)
        nn.init.zeros_(self.relevance.weight)
        self.relevance.requires_grad_(False)
        self.ungated=False

    def signal(self,word):
        q=self.relevance(code(word))
        return torch.ones_like(q) if self.ungated else ((q-.4)*2.5).clamp(0.,1.)

    def memory(self,st):
        return st.slow.flatten(1)[:,START:END]

    def branch(self,obs,st):
        # The full sentence still determines the family. Only admitted
        # words drive the strength of this action and its shape.
        selected,_=super().branch(obs,st)
        x=unpack(st.retina)[0]
        owner=identify(obs.pixels[:,1,:8,:8].flatten(1))
        activation=F.linear(contacts(self.memory(st)),self.retina.admit.weight[1:])
        act=((activation-.6)*5.).clamp(0.,1.)*((1.5-x[:,-1:])*4.).clamp(0.,1.)
        return selected,selected*act*(owner&obs.fresh[:,None])

    def coefficients(self,st):
        x=self.memory(st)
        return self.retina.trace(features(x,self.retina.cut_order)).reshape(len(x),TERMS,3)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,new,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return y,new,p
        x,previous,_,_,lit=unpack(st.retina)
        _,letter,_,_,_=unpack(new.retina)
        on=header(obs.pixels)[:,None]&identify(p.local[:,5,0].flatten(1))
        enter=on&(lit<.5)
        closing=on&~enter&(p.optical[:,34:35]>.5)
        closing=closing&((previous @ self.spelling_active)>.5)&((letter @ self.spelling_active)<.5)
        prior=torch.where(enter,0.,self.memory(st))
        word=x[:,:M]
        updated=write(prior,word,self.signal(word)*closing)
        flat=new.slow.flatten(1)
        slow=torch.cat((flat[:,:START],updated,flat[:,END:]),1)
        return y,new._replace(slow=slow.reshape_as(new.slow)),p


class Open(Content):
    """Size-matched control. Keep every word for the motor projection."""
    def __init__(self,seed):
        super().__init__(seed)
        self.ungated=True
