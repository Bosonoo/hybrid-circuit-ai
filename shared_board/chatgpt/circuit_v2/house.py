"""One extended spectral displacement and pressure readout.

The environment never selects a plan, target coordinate or segment.
The longer span and its common appearance in the previous instruction
are supervised. The interpolation uses the same strain feedback, actual
cursor, receipt, approval voltage and electrical motion outputs as before.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from alias_memory import prefix
from assent import Assent
from duet import clock,features,DURATION,IMPEDANCE,D,HARMONICS,TERMS
from fine import local
from weave import M
from word_contact import unpack

BANDS=64
LENGTH=2+2*BANDS
ORIGINAL=2*M


class Extended(nn.Linear):
    def __init__(self):
        super().__init__(M-1,3,bias=False)
        self.cue=nn.Linear(M-1,2,bias=False)
        nn.init.zeros_(self.cue.weight)
        self.requires_grad_(False)

    def forward(self,values):
        prior=F.linear(values,self.weight)
        energy,affirmative=self.cue(values).split(1,1)
        long=torch.cat((energy*0.,energy,affirmative),1)
        return torch.where(energy>.8,long,prior)


class Gallery(Assent):
    def __init__(self,seed):
        super().__init__(seed)
        self.enrol=Extended()
        self.retina.trace=nn.Linear(ORIGINAL+M,3*LENGTH,bias=False)
        nn.init.zeros_(self.retina.trace.weight)
        self.retina.trace.requires_grad_(False)
        self.spectrum=2.*math.pi*torch.arange(1,BANDS+1)
        self.interval=nn.Parameter(torch.tensor([DURATION,DURATION]),requires_grad=False)
        self.biaspoint=nn.Parameter(torch.zeros(M-1),requires_grad=False)
        self.mean_only=False

    def excitation(self,st):
        sensed=prefix(unpack(st.retina)[0])
        long=self.enrol.cue(sensed)[:,:1]>.8
        regular=features(self.memory(st),self.retina.cut_order)
        zero=torch.zeros_like(sensed) if self.mean_only else sensed-self.biaspoint
        extended=torch.cat((zero,torch.ones_like(sensed[:,:1])),1)
        current=torch.cat((regular*~long,extended*long),1)
        span=torch.where(long,self.interval[1],self.interval[0])
        return current,span

    def coefficients(self,st):
        x,_=self.excitation(st)
        return self.retina.trace(x).reshape(len(x),LENGTH,3)

    def current(self,obs,st,active):
        old=st.slow.flatten(1)
        elapsed=old[:,D+5:D+6].clamp(0.,1.)
        engaged=active>.5
        total=(old[:,D+3:D+5]+obs.displacement)*(elapsed>0.)*engaged
        total=total.clamp(-128.,128.)
        features_now,span=self.excitation(st)
        coeff=self.retina.trace(features_now).reshape(len(old),LENGTH,3)

        def evaluate(p):
            return (clock(p,self.spectrum)[:,:,None]*coeff).sum(1)

        lag=(evaluate(elapsed)[:,:2]-total).norm(dim=1,keepdim=True)
        change=active*obs.elapsed[:,None]/(span*(1.+(lag/IMPEDANCE).pow(6)))
        stage=(elapsed+change).clamp(0.,1.)*engaged
        if self.freeze_track:
            stage=stage*0.
        predicted=evaluate(stage)
        correction=0. if self.cut_motion else self.return_gain[1]
        error=self.return_gain[0]*predicted[:,:2]+correction*total
        projected=obs.cursor+local(error)
        point=(3.-(self.strip-projected[:,:,None]).abs()).clamp(0.,1.)
        pulse=point[:,1,:,None]*point[:,0,None,:]*active[:,:,None]
        if self.cut_field:
            pulse=pulse*0.
        pressure=predicted[:,2:3].sigmoid()*active
        return pulse,pressure,total,stage


def original(trace):
    """Exactly embed the old coefficients preserving their frequencies."""
    previous=trace.view(TERMS,3,ORIGINAL)
    result=trace.new_zeros((LENGTH,3,ORIGINAL))
    result[:HARMONICS+2].copy_(previous[:HARMONICS+2])
    result[2+BANDS:2+BANDS+HARMONICS].copy_(previous[HARMONICS+2:])
    return result.reshape(3*LENGTH,ORIGINAL)
