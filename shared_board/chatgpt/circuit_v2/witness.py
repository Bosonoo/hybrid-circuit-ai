"""Bind the optical confirmation to an actual prior release in this state."""
import torch
from desk import currents
from duet import clock,D
from house import LENGTH
from rearm import WEAR
from two_paint import Two,Active,stamp,lamp,surround


class Witness(Two):
    # Preserve TWO as a frozen executable control. The change here is the
    # three-level eligibility voltage just before visual confirmation.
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
        scene=obs._replace(pixels=surround(obs.pixels,seen),buttons=pressed)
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
