"""Visual affordances in one inherited recurrent transition.

A learned 11-square light filter bank pools the clicked patterns in
practice. Local drive, the remembered pigment and the pen all compete
through existing motor contacts. No task label or host-provided state.
"""
from collections import namedtuple

import torch
from torch import nn
import torch.nn.functional as F

from content import END
import contract as io
from draft import contacts
from duet import OrderedEye
from fine import Fine
from page import header
from paint_proof import sample
from weave import M
from well import neighbours
from word_contact import identify,unpack


# These extra currents are internal, computed only from the eight allowed
# observation fields and the live state, never accepted by the public tick.
Light=namedtuple("Light",io.Observation._fields+("blend","energy"))
N=8


def rough(rgb):
    # The same low-frequency operator at every location. An independently
    # visible paint receipt is an additional existing optical contact.
    z=F.avg_pool2d(rgb[:,1:2],8)[:,0]
    dx=(z[:,:,1:]-z[:,:,:-1]).abs()
    dy=(z[:,1:]-z[:,:-1]).abs()
    receipt=sample(rgb,rgb[:,:,0,0])[0]
    return torch.cat((dx.mean(1),dy.mean(2),receipt.float()),1)


def responsive(v):
    return ((v-.55)*4.).clamp(0.,1.)


def stimulus(raw,strength):
    light=(raw[:,0]+raw[:,2])*.5
    mid=light+strength*(.50-light)
    return torch.stack((mid+.40*strength,raw[:,1],mid-.40*strength),1)


def compare(image,weights):
    # Absolute value retains both foreground polarities. No argmax,
    # target identity, or extrapolation from an earlier mouse position.
    axis=image[:,0:1]-image[:,2:3]
    voltage=F.conv2d(axis,weights,padding=5).abs()
    centre=((voltage-.64)/.12).clamp(0.,1.)
    return F.max_pool2d(centre,5,stride=1,padding=2)


def currents(st):
    return st.slow.flatten(1)[:,END:END+N].split(1,1)


class DeskEye(OrderedEye):
    def sample(self,obs,prev):
        packet,s=super().sample(obs,prev)
        if not isinstance(obs,Light):
            return packet,s
        old=packet.optical
        energy=obs.energy @ self.directions
        live=old[:,32:96]+obs.blend*(energy-old[:,32:96])
        return packet._replace(optical=torch.cat((old[:,:32],live,old[:,96:]),1)),s


class Desk(Fine):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=DeskEye()
        self.habit=nn.Linear(M-1,2,bias=False)
        self.surroundings=nn.Linear(31,4,bias=False)
        self.filters=nn.Parameter(torch.zeros(2,1,11,11),requires_grad=False)
        for layer in (self.habit,self.surroundings):
            nn.init.zeros_(layer.weight)
            layer.requires_grad_(False)
        self.scramble=False

    def attend(self,obs,st):
        rgb=obs.pixels
        x,_,_,ready,_=unpack(st.retina)
        strip=identify(rgb[:,1,:8,:8].flatten(1))
        live=strip&~header(rgb)[:,None]
        fit,permission=responsive(self.habit(contacts(x))).split(1,1)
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
        return Light(*obs,mix,levels),st._replace(slow=slow.reshape_as(st.slow))

    def bias(self,st):
        value,word,ready=super().bias(st)
        mix,_,_,_,_,_,witness,_=currents(st)
        return value,word+mix*(witness-word),ready

    def branch(self,obs,st):
        route,strength=super().branch(obs,st)
        mix,_,_,_,_,canvas,_,select=currents(st)
        return route+mix*(1.-select-route),strength+mix*(canvas-strength)

    def focus(self,obs,st):
        gain,offset=super().focus(obs,st)
        mix,_,_,_,_,canvas,_,_=currents(st)
        return gain+mix*(canvas-gain),offset

    def excite(self,obs,gain,offset,total):
        if isinstance(obs,Light):
            gain=gain*(1.-obs.blend)
        return super().excite(obs,gain,offset,total)

    def spectral(self,obs,st):
        normal=super().spectral(obs,st)
        rgb=obs.pixels
        mix,_,icon,tool,palette,canvas,_,_=currents(st)
        w=self.filters.flip(0) if self.scramble else self.filters
        maps=compare(rgb,w)
        a,b=maps[:,0],maps[:,1]
        colour=neighbours(self.compare(self.predict(st),rgb),obs.cursor)
        power=(a*icon[:,:,None]+b*tool[:,:,None]+colour*palette[:,:,None]).clamp(0.,1.)
        # The actual frame contains the pointer. Keep the tiny occlusion.
        x=self.strip-obs.cursor[:,0,None].round()
        y=self.strip-obs.cursor[:,1,None].round()
        hide=(x[:,None,:].abs()<=1)&(y[:,:,None].abs()<=1)
        power=power.masked_fill(hide,0.)
        field=stimulus(rgb,power)
        return normal+mix[:,:,None,None]*(field-normal)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        assert type(obs) is io.Observation
        if cut:
            return super().tick(obs,st,text,valid,cut)
        light,charged=self.attend(obs,st)
        return super().tick(light,charged,text,valid,cut)
