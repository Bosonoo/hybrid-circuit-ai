"""Temporal displacement and pressure currents in a single circuit tick.

No shape classes, stroke boundaries, cursor destinations or tool calls.
There is one projection of visually read contacts, one body integral and
one phase that may keep advancing through a release. The device still sees
only voltage levels. Previous coefficients are frozen.
"""
import math

import torch
from torch import nn

from affirm import Affirm
from coat import Coat
from draft import contacts
from page import header
from wave_field import basis,WaveEye
from weave import M,GAIN
from word_contact import identify,unpack,D

HARMONICS=32
TERMS=2+2*HARMONICS
DURATION=4.40
IMPEDANCE=3.


def clock(at,rates):
    return torch.cat((torch.ones_like(at),basis(at,rates)),1)


def features(x,cut=False):
    last=x[:,:M]/(GAIN*math.sqrt(M))
    return torch.cat((contacts(x),last*0. if cut else last,torch.ones_like(last[:,:1])),1)


class OrderedEye(WaveEye):
    def __init__(self):
        super().__init__()
        self.admit=nn.Linear(M-1,2,bias=False)
        self.trace=nn.Linear(2*M,3*TERMS,bias=False)
        self.cut_order=False
        for layer in (self.admit,self.trace):
            nn.init.zeros_(layer.weight)
            layer.requires_grad_(False)

    def admission(self,x):
        a=self.admit(contacts(x))
        route=((a[:,:1]-.6)*5.).clamp(0.,1.)
        act=((a[:,1:]-.6)*5.).clamp(0.,1.)
        return route,act*((1.5-x[:,-1:])*4.).clamp(0.,1.)

    def evidence(self,x):
        old=super().evidence(x)
        route,act=self.admission(x)
        # As for the trained single strokes, stimulate the refusal or
        # drag polarity of the shared motor input on a scanned request.
        z=torch.zeros_like(act)
        potential=torch.cat((1.-act,z,z,act),1)
        return old+route*(potential-old)


class Duet(Coat):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=OrderedEye()
        self.register_buffer("spectrum",2.*math.pi*torch.arange(1,HARMONICS+1),persistent=False)
        self.freeze_track=False

    def branch(self,obs,st):
        x,_,_,ready,_=unpack(st.retina)
        owner=identify(obs.pixels[:,1,:8,:8].flatten(1))
        route,act=self.retina.admission(x)
        selected=route*ready*(~header(obs.pixels)[:,None])
        return selected,selected*act*(owner&obs.fresh[:,None])

    def focus(self,obs,st):
        # This is also used by the legacy spectral and redirection contacts.
        g,d=super().focus(obs,st)
        selected,active=self.branch(obs,st)
        return (1.-selected)*g+active,d

    def coefficients(self,st):
        x=unpack(st.retina)[0]
        return self.retina.trace(features(x,self.retina.cut_order)).reshape(len(x),TERMS,3)

    def current(self,obs,st,active):
        old=st.slow.flatten(1)
        elapsed=old[:,D+5:D+6].clamp(0.,1.)
        total=(old[:,D+3:D+5]+obs.displacement)*(elapsed>0.)*active
        total=total.clamp(-128.,128.)
        coeff=self.coefficients(st)

        def evaluate(p):
            return (clock(p,self.spectrum)[:,:,None]*coeff).sum(1)

        lag=(evaluate(elapsed)[:,:2]-total).norm(dim=1,keepdim=True)
        change=obs.elapsed[:,None]/(DURATION*(1.+(lag/IMPEDANCE).pow(6)))
        stage=(elapsed+change).clamp(0.,1.)*active
        if self.freeze_track:
            stage=stage*0.
        predicted=evaluate(stage)
        correction=0. if self.cut_motion else self.return_gain[1]
        projected=obs.cursor+self.return_gain[0]*predicted[:,:2]+correction*total
        point=(3.-(self.strip-projected[:,:,None]).abs()).clamp(0.,1.)
        pulse=point[:,1,:,None]*point[:,0,None,:]*active[:,:,None]
        if self.cut_field:
            pulse=pulse*0.
        pressure=predicted[:,2:3].sigmoid()*active
        return pulse,pressure,total,stage

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut:
            return super().tick(obs,st,text,valid,cut)
        scene=obs if self.no_hue else obs._replace(pixels=self.spectral(obs,st))
        sel,active=self.branch(scene,st)
        gain,line=super().focus(scene,st)
        gain=gain*(1.-sel)
        travelled=self.integrate(scene,st,gain)
        offset,level=self.wave_drive(scene,st,gain,line,travelled)
        light=self.excite(scene,gain,offset,travelled)
        pulse,pressure,total,stage=self.current(scene,st,active)
        r,g,b=light.unbind(1)
        mixed=torch.stack((r+pulse*(.9-r),g,b+pulse*(.1-b)),1)
        y,new,p=Affirm.tick(self,scene._replace(pixels=mixed),st,text,valid,cut)
        old=new.slow.flatten(1)
        slow=torch.cat((old[:,:D],travelled,level,total,stage,old[:,D+6:]),1)
        left=y.pressure[:,:1]
        value=(1.-sel)*left+pressure
        output=y._replace(pressure=torch.cat((value,y.pressure[:,1:]),1))
        return output,new._replace(slow=slow.reshape_as(new.slow)),p
