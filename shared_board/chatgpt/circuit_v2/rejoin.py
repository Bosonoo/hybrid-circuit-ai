"""Hold the drawing phase until the hand returns to its own last contact."""
from collections import namedtuple

import torch
from torch import nn
from desk import currents
from duet import D
from fine import local
from mature import Live,RecentSpeed
from steady import gain


Stitch=namedtuple("Stitch",Live._fields+("stitch",))


def integrate(trace,step,interrupt,closed):
    # Displacement on the interruption tick is already part of the ink.
    # All subsequent *measured* travel counts, including the ribbon visit.
    remaining=trace[:,1:3]-step
    distance=remaining.norm(dim=1,keepdim=True)
    value=torch.cat((trace[:,:1],remaining,distance),1)
    keep=(trace[:,:1]>.5)&~closed
    seed=torch.cat((torch.ones_like(distance),step*0.,torch.full_like(distance,128.)),1)
    return torch.where(interrupt,seed,value*keep)


class Rejoin(RecentSpeed):
    erase=False

    def __init__(self,seed):
        super().__init__(seed)
        self.near_coeff=nn.Parameter(torch.zeros(2),requires_grad=False)

    def initial(self,batch):
        st=super().initial(batch)
        return Stitch(*st,st.held.new_zeros(batch,4))

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["reentry"]=4
        return d

    def current(self,obs,st,active):
        pulse,pressure,total,stage=super().current(obs,st,active)
        # The original permission circuit must already be driving the
        # drawing. The ribbon and text path never receive this current.
        free=obs.buttons[:,:2].amax(1,keepdim=True)<.5
        eligible=(active>.5)&(st.pause.resumed>.5)&(st.stitch[:,:1]>.5)&free
        error=st.stitch[:,1:3]-obs.displacement
        near=gain(st.stitch[:,3:4],error.norm(dim=1,keepdim=True),self.near_coeff)
        projected=obs.cursor+local(self.return_gain[0]*error)
        point=(3.-(self.strip-projected[:,:,None]).abs()).clamp(0.,1.)
        site=point[:,1,:,None]*point[:,0,None,:]*active[:,:,None]
        if self.cut_field:
            site=site*0.
        wait=st.slow.flatten(1)[:,D+5:D+6]
        return (torch.where(eligible[:,:,None],site,pulse),
                torch.where(eligible,pressure*near,pressure),
                total,torch.where(eligible,wait,stage))

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,new,p=super().tick(obs,st,text,valid,cut)
        held=obs.buttons[:,:1]>.5
        interrupt=(st.pause.pending<.5)&(new.pause.pending>.5)&held
        closed=(st.pause.resumed>.5)&(currents(st)[5]>.5)&held
        trace=integrate(st.stitch,obs.displacement,interrupt,closed)
        if self.erase:
            trace=trace*0.
        return y,Stitch(*new,trace),p


class Erased(Rejoin):
    """Branch control. Same weights, continuously erase four numbers."""
    erase=True
