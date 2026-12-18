"""A fast chronological trace before personal memory, inside the existing state.

The original write contact is a sum of words. Add two leaky 40-value
traces. The first receives every scanned character. The other receives
the same signal up to the last word, then its following punctuation.
An electrical comparison with approved practice traces can inhibit a
deposit. No text, label, permission or saved snapshot enters this step.
"""
import torch
from torch import nn

from alias_memory import Alias,ROWS,SIZE,START,STOP,archive,signals,prefix
from assent import Assent,THRESHOLD
from ground import Easel
from page import header
from paint_proof import sample
import twin
from word_contact import identify,unpack


K=40
RANK=4
END=STOP+2*K
assert END<=ROWS*SIZE
LIMIT=.02


def rotate(x,light):
    return .99*torch.roll(x,9,1)+.01*light


def accumulate(x,light):
    # No position information. Same 40 currents and peak nominal range.
    return x+.01*light


def charge(memory,light,alpha,previous,scan,step=rotate):
    full,omitted=memory.split(K,1)
    # On a word onset, hold the full previous line. Inside a word
    # keep the held prefix. Punctuation continues on both circuits.
    first=alpha&~previous
    a=step(full,light)
    b=torch.where(first,full,torch.where(alpha,omitted,step(omitted,light)))
    return torch.where(scan,torch.cat((a,b),1),memory)


def residual(x,subspace):
    return (x-(x @ subspace.T) @ subspace).norm(dim=1,keepdim=True)


class Series(Assent):
    def __init__(self,seed):
        super().__init__(seed)
        self.chronology_basis=nn.Parameter(torch.zeros(RANK,K),requires_grad=False)

    def chronological(self,st,p,old,last,owner):
        enter=owner&(old[4]<.5)
        prior=st.slow.flatten(1)[:,STOP:END]
        prior=torch.where(enter,0.,prior)
        scan=owner&(p.optical[:,34:35]>.5)
        prev=((old[1] @ self.spelling_active)>.5)&~enter
        alpha=(last @ self.spelling_active)>.5
        light=last @ self.spelling_signs[:,:K]
        return charge(prior,light,alpha,prev,scan)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        # Enter the one shared visual and device transition once. Perform
        # the Assent write below, with the additional eligibility contact.
        out,new,p=super(Alias,self).tick(obs,st,text,valid,cut)
        if cut:
            return out,new,p
        old=unpack(st.retina)
        x,last,_,ready,_=unpack(new.retina)
        owner=header(obs.pixels)[:,None]&identify(p.local[:,5,0].flatten(1))
        ordered=self.chronological(st,p,old,last,owner)
        inside=residual(ordered[:,K:],self.chronology_basis)<=LIMIT
        edge=(ready>.5)&(old[3]<.5)&owner&obs.fresh[:,None]
        key=twin.contacts(x)
        before_name=prefix(x)
        save,read,allow=(self.enrol(before_name)>.80).split(1,1)
        framed,_=sample(obs.pixels,obs.pixels[:,:,0,0])
        pixels=obs.pixels[:,:,6:12,108:120].mean((2,3))
        before=archive(st)
        known=self.distance(torch.cat((before_name,last),1))<=THRESHOLD
        confirmed=edge&save&~read&framed&known&inside
        permitted=edge&read&allow&~save
        weights=self.field.acquire(before,key,pixels,confirmed,permitted)
        familiar,spectrum,_,_=self.field.response(before,key)
        currents=torch.cat((read,allow,familiar,spectrum),1)
        saved=torch.where(edge,currents,signals(st))*ready
        flat=new.slow[:,:ROWS].flatten(1)
        fast=torch.cat((flat[:,:START],saved,ordered,flat[:,END:]),1)
        updated=torch.cat((fast.reshape_as(before),weights),1)
        return out,new._replace(slow=updated),p


class Ordered(Easel,Series):
    """Retain the same optics, native links, personal layout and timing."""
