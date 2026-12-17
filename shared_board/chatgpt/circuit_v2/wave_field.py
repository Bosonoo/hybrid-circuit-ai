"""A request can excite a curved *internal* focus in the live circuit.

A continuously accumulating voltage drives quadrature contacts. The scanner
projects directly onto coefficients, with no name table or waypoint lookup.
The ordinary pressure, release and steering pathways drive the actual device.
"""
import math
import torch
from torch import nn

from affirm import Affirm
from draft import contacts
from refocus import Refocus,RefocusEye
from weave import M
from word_contact import unpack,D


HARMONICS=10
TERMS=1+2*HARMONICS
SCALE=28.
SPEED=95.
LAG=6.


def basis(phase,rates):
    angle=phase*rates
    return torch.cat((phase,angle.sin(),angle.cos()-1.),1)


class WaveEye(RefocusEye):
    def __init__(self):
        super().__init__()
        self.wave=nn.Linear(M-1,7+2*TERMS,bias=False)
        nn.init.zeros_(self.wave.weight)
        self.wave.requires_grad_(False)

    def field(self,x):
        return self.wave(contacts(x))

    def plan(self,x):
        strength,offset,role=super().plan(x)
        new=self.field(x)[:,:5]
        member=((new[:,:1]-.6)*5.).clamp(0.,1.)
        can=((new[:,4:5]-.6)*5.).clamp(0.,1.)
        can=can*((1.5-x[:,-1:])*4.).clamp(0.,1.)
        return (strength+member*(can-strength),offset,role+member*(new[:,1:]-role))


class Wave(Refocus):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=WaveEye()
        self.register_buffer("rates",2.*math.pi*torch.arange(1,HARMONICS+1),persistent=False)
        self.freeze_phase=False
        self.cut_lag=False

    def wave_drive(self,obs,st,gain,line,travelled):
        x=unpack(st.retina)[0]
        w=self.retina.field(x)
        gate=((w[:,:1]-.6)*5.).clamp(0.,1.)
        size=SCALE*w[:,5:6].clamp(.25,1.25)
        length=(size*4.*w[:,6:7]).clamp(8.,180.)
        coupling=w[:,7:].reshape(len(x),TERMS,2)
        phase=st.slow.flatten(1)[:,D+2:D+3].clamp(0.,1.)
        def response(at):
            return size*(basis(at,self.rates)[:,:,None]*coupling).sum(1)
        error=(response(phase)-travelled).norm(dim=1,keepdim=True)
        impedance=0. if self.cut_lag else (error/LAG).pow(6)
        current=(SPEED*obs.elapsed[:,None])/(length*(1.+impedance))
        level=(phase+current).clamp(0.,1.)*obs.buttons[:,:1]*gain*gate
        if self.freeze_phase:
            level=level*0.
        bend=response(level)
        return line+gate*(bend-line),level

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut:
            return super().tick(obs,st,text,valid,cut)
        gain,line=self.focus(obs,st)
        travelled=self.integrate(obs,st,gain)
        offset,level=self.wave_drive(obs,st,gain,line,travelled)
        light=self.excite(obs,gain,offset,travelled)
        # The original single conductance step. No second policy or host loop.
        out,after,p=Affirm.tick(self,obs._replace(pixels=light),st,text,valid,cut)
        old=after.slow.flatten(1)
        slow=torch.cat((old[:,:D],travelled,level,old[:,D+3:]),1)
        return out,after._replace(slow=slow.reshape_as(after.slow)),p
