"""Two separately measurable effects on the same frozen WITNESS arm."""
from collections import namedtuple
import torch
from torch import nn
from desk import currents
from duet import clock,D
from house import LENGTH
from paint_proof import sample
from rearm import WEAR
from two_paint import Two,Active,stamp,lamp,surround
from witness import Witness


Stable=namedtuple("Stable",Active._fields+("velocity",))


def gain(before,current,coeff):
    latest=torch.maximum(before,current)
    return (coeff[0]+coeff[1]*latest).sigmoid()


def regulate(observed,output,amplitude,eligible):
    first=output[:,:2]
    level=torch.where((observed[:,:2]<.5)&eligible,first*amplitude,first)
    return torch.cat((level,output[:,2:]),1)


class Stability:
    state_type=Stable

    def __init__(self,seed):
        super().__init__(seed)
        self.settle=nn.Parameter(torch.zeros(2),requires_grad=False)

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["speed"]=1
        return d

    def initial(self,batch):
        s=super().initial(batch)
        return self.state_type(*s,s.held.new_zeros(batch,1))

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,new,p=super().tick(obs,st,text,valid,cut)
        speed=obs.displacement.norm(dim=1,keepdim=True)
        applied=gain(st.velocity,speed,self.settle)
        eligible=(st.arm.routing>.5)&(currents(new)[5]>.5)
        pressure=regulate(obs.buttons,y.pressure,applied,eligible)
        out=y if cut else y._replace(pressure=pressure)
        return out,self.state_type(*new,speed),p


class Settle(Stability,Witness):
    """S alone."""


class Pupil(Witness):
    """P alone. Keep the original test runnable in witness.py."""
    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut:
            y,new,p=super(Two,self).tick(obs,st,text,valid,cut)
            return y,Active(*new,st.arm),p
        arm=st.arm
        requested=arm.routing>.5
        shown,match=lamp(obs.pixels,arm.second[:,1:])
        returned=(st.held[:,1:2]>.5)&(obs.buttons[:,1:2]<.5)
        eligible=requested&(returned|(arm.proof.abs()>.5))
        seen=eligible&shown
        correct=seen&match&obs.fresh[:,None]
        confirmed=correct&(arm.charge>.5)
        proof=(arm.proof>.5)|confirmed
        refreshed=confirmed&(arm.proof<.5)
        blocked=(seen|proof)&~confirmed
        potential=torch.where(proof,1.,-eligible.float())
        arm=arm._replace(proof=potential,charge=correct.float())
        live=stamp(st._replace(arm=arm),arm,blocked)
        # A changed and confirmed visual consequence reduces the existing
        # refractory voltage. It cannot create a contact or aim the hand.
        activity=live.retina.activity
        wear=activity[:,WEAR:WEAR+1]*~refreshed
        activity=torch.cat((activity[:,:WEAR],wear,activity[:,WEAR+1:]),1)
        live=live._replace(retina=live.retina._replace(activity=activity))
        # The same pressure receptor is active on either physical button
        # during a two-pigment task. Preserve all actual applied levels.
        main=torch.maximum(obs.buttons[:,:1],obs.buttons[:,1:2]*requested)
        pressed=torch.cat((main,obs.buttons[:,1:]),1)
        # The two marks must actually be present before using the second
        # pigment to predict paper. A popup with a framed sample alone
        # does not justify suppressing light inside the palette itself.
        _,first=sample(obs.pixels,arm.first[:,1:])
        field=surround(obs.pixels,seen)
        surface=torch.where((first&match)[:,:,None,None],field[:,:,16:],obs.pixels[:,:,16:])
        raw=torch.cat((field[:,:,:16],surface),2)
        scene=obs._replace(pixels=raw,buttons=pressed)
        y,new,p=super(Two,self).tick(scene,live,text,valid,cut)
        new=new._replace(held=torch.cat((obs.buttons,obs.keys),1))
        next_arm=self.phrase(live,new,obs,p)
        new=stamp(new,next_arm,blocked)
        palette,canvas=currents(new)[4:6]
        stage=new.slow.flatten(1)[:,D+5:D+6]
        coeff=self.form(arm.features).reshape(len(stage),LENGTH,4)[:,:,3]
        side=(coeff*clock(stage,self.spectrum)).sum(1,keepdim=True).sigmoid()
        finger=self.finger(torch.cat((palette*~proof,canvas*side),1))
        right=requested&(finger>.5)
        a,b=y.pressure[:,:2].split(1,1)
        pressure=torch.cat((torch.where(right,b,a),torch.where(right,a,b),y.pressure[:,2:]),1)
        return y._replace(pressure=pressure),Active(*new,next_arm),p


class Steady(Stability,Pupil):
    """The joint exposure of S and P."""
