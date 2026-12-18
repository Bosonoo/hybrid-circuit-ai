"""Mutual inhibition within the electrical device terminal.

No scene labels, target coordinates, clock index or gesture plan enter.
The output is the raw policy proposal, prior to any application veto.
"""
from collections import namedtuple
import torch
from torch import nn
import contract as io
from desk import currents
from page import header
from pane_field import HEIGHT,WIDTH
from scribe import banner,found
from scriber import Scriber,Bound


Timed=namedtuple("Timed",Bound._fields+("priming",))
COUPLINGS=("modifier","motion","dwell")


def phase(out,obs,prior,writing,copying,eligible,links):
    # While a new ordinary contact is rising, allow no change to a
    # held modifier on that same beat. A shift *before* it is possible.
    held=obs.keys[:,:io.K]
    load=out.keys[:,1:]
    onset=((load>=.65)&(held<.5)).any(1,keepdim=True)
    latch=links[0]*(writing&onset)
    modifiers=out.modifiers*(1.-latch)+obs.keys[:,io.K:]*latch

    # Printing and movement use competing terminals. Preserve the
    # original direction voltages, suppress the move and pressure rails.
    free=1.-links[1]*copying
    drives=torch.cat((out.drives[:,:4],out.drives[:,4:5]*free),1)

    # Remember pressure *before* this correction. A delayed onset
    # never delays a release or attenuates an already held contact.
    pulse=out.pressure[:,:2]
    window=eligible&(obs.buttons[:,:2]<.5)
    factor=1.-links[2]*window*(1.-prior)
    pressure=torch.cat((pulse*factor,out.pressure[:,2:]),1)*free
    stored=pulse*eligible*free
    return out._replace(pressure=pressure,modifiers=modifiers,drives=drives),stored


class ContactTime(Scriber):
    def __init__(self,seed):
        super().__init__(seed)
        # Fixed connection strengths. Interventions disconnect one.
        self.time_links=nn.Parameter(torch.ones(3),requires_grad=False)

    def initial(self,n):
        x=super().initial(n)
        return Timed(*x,x.held.new_zeros(n,2))

    def dimensions(self,s):
        info=super().dimensions(s)
        info["state"]["priming"]=2
        return info

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if obs.pixels.shape[-2:]==(HEIGHT,WIDTH):
            obs,lens=self.observe_field(obs,st)
            st=st._replace(lens=lens)
        out,live,packet=super().tick(obs,st,text,valid,cut)
        copying=found(banner(obs.pixels[:,0]),self.source_mark)
        writing=header(obs.pixels)[:,None]|copying
        active=(st.arm.routing>.5)&(currents(live)[5]>.5)
        refined,contact=phase(out,obs,st.priming,writing,copying,active,self.time_links)
        return out if cut else refined,Timed(*live,contact),packet
