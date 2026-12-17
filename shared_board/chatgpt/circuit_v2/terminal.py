"""V2BR. Same number of contact weights, moved to a one-way output tap."""
import torch
from torch import nn
from actuator import Actuator,ExtraSynapses,ToolVision,FEATURES
import checkpoint as ck
import surface as ui


class Tap(ExtraSynapses):
    def forward(self,sense):
        return self.old(sense[...,:160])


class Terminal(Actuator):
    def __init__(self,seed):
        super().__init__(seed)
        self.core.mix=Tap(self.core.mix.old)
        self.disconnect=False

    def contact(self,top,cues):
        v=top.clamp(.000001,.999999)
        if self.disconnect:
            v=torch.full_like(v,.5)
        x=self.core.mix.contact(cues)
        # A voltage divider. Multiplying the upper and lower rails by
        # exp(+m) and exp(-m) shifts log odds by 2m. Unit gain at zero.
        u=2.*torch.tanh(.5*x)
        sampled=(torch.logit(v)+2.*u).sigmoid()
        return self.switches(2.*sampled-1.)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,live,packet=super().tick(obs,st,text,valid,cut)
        cues=packet.optical[:,32:]
        if text is not None:
            cues=cues*(~valid)
        if cut:
            cues=cues*0.
        top=live.charges.v4
        new=out._replace(pressure=self.contact(top,cues).sigmoid())
        # This is a cache of this same tick's frozen voltages for the
        # training loss. It never enters a later state or sensor input.
        cache=packet._replace(optical=torch.cat((packet.optical[:,:32],cues,top),1))
        return new,live,cache

    def sequence(self,packets,charge):
        top=packets.optical[...,32+FEATURES:]
        z=self.contact(top,packets.optical[...,32:32+FEATURES])
        return None,z,top,None


def read(item):
    with torch.serialization.safe_globals([ToolVision,ui.Task,ui.Stage]):
        return ck.read(item)


def load(item,device,cls=Terminal):
    d=read(item)
    seed=d["config"]["seed"]
    ck.initialise(seed)
    net=cls(seed).start_from(d).to(device)
    return net,d
