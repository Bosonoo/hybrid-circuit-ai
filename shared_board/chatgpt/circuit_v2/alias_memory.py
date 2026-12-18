"""Single-state slow visual contact. No optical target, word list or host command.

The last electrical word addresses a 24 by 90 projection inside the
recurrent state. Unit-normalized keys teach their own recognition response
and the three spectral bands of a visible colour, on a confirmed edge.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from content import END
from desk import Light,N,currents,responsive,rough
from draft import contacts
from page import header
from paint_proof import sample
from paperlight import Studio
from rearm import SLOT,WEAR,depress
from weave import GAIN,M
from word_contact import identify,unpack

ROWS=24
BINS=22
SIZE=ROWS+3*BINS
START=SLOT+4
STOP=START+6
assert STOP<=ROWS*SIZE


def grown(st):
    assert st.slow.shape[1:]==(ROWS,SIZE)
    return st._replace(slow=F.pad(st.slow,(0,0,0,ROWS)))


def archive(st):
    return st.slow[:,ROWS:]


def signals(st):
    return st.slow.flatten(1)[:,START:STOP]


def with_archive(st,w):
    assert archive(st).shape==w.shape
    return st._replace(slow=torch.cat((st.slow[:,:ROWS],w),1))


def prefix(x):
    # Sum of the other word currents. The final contact is the address.
    return (x[:,M:-1]-x[:,:M-1])/(GAIN*math.sqrt(M-1))


def address(x):
    return F.normalize(x[:,:ROWS],dim=1,eps=1.e-5)


def target(key,colour):
    u=torch.arange(BINS,device=key.device)
    d=(colour[:,:,None]*(BINS-1)-u)/1.15
    return torch.cat((key,torch.exp(-.5*d.square()).flatten(1)),1)


def apply_key(state,key):
    return (state*key[:,:,None]).sum(1)


def association(state,key,colour,enabled):
    y=target(key,colour)
    delta=key[:,:,None]*(y-apply_key(state,key))[:,None]
    return torch.where(enabled[:,:,None],(state+delta).clamp(-1.,1.),state)


def inspect(state,key):
    r=apply_key(state,key)
    affinity=(r[:,:ROWS]*key).sum(1,keepdim=True)
    bands=r[:,ROWS:].reshape(-1,3,BINS)
    strength=bands.amax(2).amin(1,keepdim=True)
    visible=(affinity>=.70)&(strength>=.55)
    # Competing colour charges rather than a table of discrete paint names.
    mass=bands.clamp_min(0.).pow(4)
    pos=torch.linspace(0.,1.,BINS,device=key.device)
    rgb=(mass*pos).sum(2)/mass.sum(2).clamp_min(1.e-6)
    return visible,rgb,affinity,strength


class Alias(Studio):
    def __init__(self,seed):
        super().__init__(seed)
        self.enrol=nn.Linear(M-1,3,bias=False)
        nn.init.zeros_(self.enrol.weight)
        self.enrol.requires_grad_(False)

    def initial(self,batch):
        return grown(super().initial(batch))

    def predict(self,st):
        normal=super().predict(st)
        s=signals(st)
        return torch.where((s[:,:1]*s[:,2:3])>.5,s[:,3:],normal)

    # Same contact calculation as Desk plus Rearm. Only a *read* request
    # can replace the old permission with an active, recognised association.
    def attend(self,obs,st):
        rgb=obs.pixels
        x,_,_,ready,_=unpack(st.retina)
        strip=identify(rgb[:,1,:8,:8].flatten(1))
        live=strip&~header(rgb)[:,None]
        fit,permission=responsive(self.habit(contacts(x))).split(1,1)
        request,allow,familiar,_,_,_=signals(st).split(1,1)
        fit=fit+request*(1.-fit)
        permission=permission+request*(allow*familiar-permission)
        mix=fit*ready*live
        intent=permission*((1.5-x[:,-1:])*4.).clamp(0.,1.)*obs.fresh[:,None]
        drive=responsive(self.surroundings(rough(rgb)))*intent
        icon,tool,palette,canvas=drive.split(1,1)
        previous=currents(st)[4]
        # Keep the contact across the actual release. A chip cannot
        # authorise the mark until the receipt responds to fresh light.
        carry=previous*(st.held[:,:1]>.5)
        witness=torch.maximum(palette,carry)
        select=(icon+tool+palette).clamp(0.,1.)
        active=(select+canvas).clamp(0.,1.)
        levels=torch.cat((1.-active,select,select*0.,canvas),1)
        extra=torch.cat((mix,intent,icon,tool,palette,canvas,witness,select),1)
        flat=st.slow.flatten(1)
        slow=torch.cat((flat[:,:END],extra,flat[:,END+N:]),1)
        pattern=torch.cat((icon,tool,palette,canvas),1)
        activity=st.retina.activity
        after,memory=depress(slow[:,SLOT:SLOT+4],pattern,mix,activity[:,WEAR:WEAR+1])
        slow=torch.cat((slow[:,:SLOT],after,slow[:,SLOT+4:]),1)
        activity=torch.cat((activity[:,:WEAR],memory,activity[:,WEAR+1:]),1)
        retina=st.retina._replace(activity=activity)
        return Light(*obs,mix,levels),st._replace(retina=retina,slow=slow.reshape_as(st.slow))

    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,new,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return out,new,p
        old=unpack(st.retina)
        x,_,_,ready,_=unpack(new.retina)
        owner=header(obs.pixels)[:,None]&identify(p.local[:,5,0].flatten(1))
        edge=(ready>.5)&(old[3]<.5)&owner&obs.fresh[:,None]
        key=address(x)
        save,read,allow=(self.enrol(prefix(x))>.80).split(1,1)
        framed,_=sample(obs.pixels,obs.pixels[:,:,0,0])
        pixels=obs.pixels[:,:,6:12,108:120].mean((2,3))
        before=archive(st)
        confirmed=edge&save&~read&framed
        # An inactive or ambiguous event cannot update a personal connection.
        weights=association(before,key,pixels,confirmed)
        familiar,spectrum,_,_=inspect(before,key)
        currents_new=torch.cat((read,allow,familiar,spectrum),1)
        saved=torch.where(edge,currents_new,signals(st))
        # Only while the instruction remains present. A new unmarked page
        # cannot recruit an earlier alias in place of the current preference.
        saved=saved*ready
        flat=new.slow[:,:ROWS].flatten(1)
        fast=torch.cat((flat[:,:START],saved,flat[:,STOP:]),1)
        updated=torch.cat((fast.reshape_as(before),weights),1)
        return out,new._replace(slow=updated),p
