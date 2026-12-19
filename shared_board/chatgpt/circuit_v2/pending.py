"""Persist a suspended optical plan while the same hand types and listens.

The pause is elicited by disappearance of the surface during unfinished
travel. Time, body, observations and nonlinguistic state keep evolving.
A changed goal competes through the existing palette and pressure contacts.
Only physical feedback and visible consequences can release the old phase.
"""
from collections import namedtuple
import torch
from torch.nn import functional as F
from content import END
from desk import currents,stimulus,N
from duet import D
from page import header
from paint_proof import sample
from recital import Recital,Talk,FIELDS,fresh
from two_paint import Active,Arm,lamp
from well import neighbours
from witness import Witness
from word_contact import identify


Pause=namedtuple("Pause","pending report resumed used seek receipt checked talk")
State=namedtuple("State",Active._fields+("pause",))


def begin(x):
    zero=x.new_zeros(len(x),1)
    return Pause(zero,zero.clone(),zero.clone(),zero.repeat(1,4),zero.clone(),
                  zero.clone(),zero.clone(),fresh(x))


def bind(mask,a,b):
    return Arm(*(torch.where(mask,l,r) for l,r in zip(a,b,strict=True)))


def separate(pixels):
    # Reserve this toolbar segment for small physical samples. Only the
    # ordinary drawing estimate attenuates it. The search sees raw light.
    band=pixels[:,:,:16,10:74]
    paper=pixels[:,:,:1,76:77]
    return F.pad(paper-band,(10,54,0,112))


def evidence(obs,st):
    strip=identify(obs.pixels[:,1,:8,:8].flatten(1))
    live=strip&~header(obs.pixels)[:,None]
    visible=live&obs.fresh[:,None]
    frame,first=sample(obs.pixels,st.arm.first[:,1:])
    second,old=lamp(obs.pixels,st.arm.second[:,1:])
    _,new=lamp(obs.pixels,st.pause.talk.offer[:,1:])
    return live,visible&frame&second&first,old,new


def release(obs,st):
    # Closed-loop permission. Require two consecutive observations of both
    # samples. The positive branch needs this hand's observed right release.
    live,shown,original,rival=evidence(obs,st)
    q=st.pause
    r=q.talk
    canvas=currents(st)[5]>.5
    phase=st.slow.flatten(1)[:,D+5:D+6]
    busy=(st.arm.permit>.5)&(st.arm.proof>.5)&(phase>0.)&(phase<1.)
    interrupt=busy&canvas&~live&(q.resumed<.5)
    pending=(q.pending>.5)|interrupt
    pressed=st.held[:,1:2]>.5
    up=obs.buttons[:,1:2]<.5
    sent=((q.receipt>.5)|((q.seek>.5)&pressed&up))&pending
    before=shown&original&~sent
    after=shown&rival&sent
    check=before.float()-after.float()
    agreed=before&(q.checked>.5)
    achieved=after&(q.checked<-.5)
    yes=pending&(r.consent>.5)
    no=pending&(r.consent<-.5)
    start=achieved&yes|agreed&no
    tune=yes&agreed
    hold=pending&~start
    current=q._replace(pending=hold.float(),seek=tune.float(),receipt=sent.float(),
                      checked=check*hold,resumed=((q.resumed>.5)|start).float())
    return current,start,hold,tune,shown


class Pending(Witness,Recital):
    def initial(self,batch):
        s=super().initial(batch)
        return State(*s,begin(s.held))

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["deliberation"]=sum(FIELDS.values())+10
        return d

    def attend(self,obs,st):
        light,live=super().attend(obs,st)
        select=st.pause.seek>.5
        # Existing palette response whenever physical paint disagrees with
        # the agreed spectrum. No coordinate is transmitted to the hand.
        one=select.float()
        z=one*0.
        pulse=torch.cat((one,one,z,z,one,z,one,one),1)
        flat=live.slow.flatten(1)
        extra=torch.where(select,pulse,flat[:,END:END+N])
        updated=torch.cat((flat[:,:END],extra,flat[:,END+N:]),1)
        levels=torch.where(select,torch.cat((z,one,z,z),1),light.energy)
        return light._replace(energy=levels),live._replace(slow=updated.reshape_as(live.slow))

    def ribbon_field(self,expected,light):
        return self.compare(expected,light)

    def spectral(self,obs,st):
        usual=super().spectral(obs,st)
        light=obs.pixels
        expected=st.pause.talk.offer[:,1:]
        field=self.ribbon_field(expected,light)
        area=F.pad(field[:,:16,10:74],(10,54,0,112))
        match=neighbours(area,obs.cursor)
        x=self.strip-obs.cursor[:,0,None].round()
        y=self.strip-obs.cursor[:,1,None].round()
        hidden=(x[:,None,:].abs()<=1)&(y[:,:,None].abs()<=1)
        ribbon=stimulus(light,match.masked_fill(hidden,0.))
        return torch.where((st.pause.seek>.5)[:,:,None,None],ribbon,usual)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut:
            y,new,p=super().tick(obs,st,text,valid,cut)
            return y,State(*new,st.pause),p._replace(optical=p.optical[:,:44])
        q,start,hold,tune,shown=release(obs,st)
        arm=st.arm
        accept=start&(q.talk.consent>.5)
        active=arm._replace(second=torch.where(accept,q.talk.offer,arm.second),
               permit=arm.permit*(~hold|tune),charge=torch.where(start,1.,arm.charge))
        # The completed request remains available while the owner pane
        # temporarily obscures the drawing surface.
        v=st.retina.activity
        ready=torch.where(hold|start,1.,v[:,-2:-1])
        retina=st.retina._replace(activity=torch.cat((v[:,:-2],ready,v[:,-1:]),1))
        live=st._replace(arm=active,retina=retina,pause=q)
        hidden=shown&~tune&(active.routing>.5)
        filtered=obs.pixels+separate(obs.pixels)*hidden[:,:,None,None]
        y,new,p=super().tick(obs._replace(pixels=filtered),live,text,valid,cut)
        talk=Talk(*p.optical[:,44:].split(tuple(FIELDS.values()),1))
        # The palette pressure is the existing earned click, expressed on
        # the second button while the new pigment is under consideration.
        left,right=y.pressure[:,:2].split(1,1)
        select=torch.cat((right,left,y.pressure[:,2:]),1)
        y=y._replace(pressure=torch.where(tune,select,y.pressure))
        # Preserve elapsed travel but absorb the entire detour in physical
        # displacement, including the last applied step before the question.
        old=st.slow.flatten(1)
        next_state=new.slow.flatten(1)
        xy=old[:,D+3:D+5]+obs.displacement
        waiting=torch.cat((xy,old[:,D+5:D+6]),1)
        track=torch.where(hold,waiting,next_state[:,D+3:D+6])
        after=torch.cat((next_state[:,:D+3],track,next_state[:,D+6:]),1)
        # Remember the measured sample only after the secondary has been
        # used on the returning surface. A proposed change cannot stand in.
        painted=(q.resumed>.5)&(currents(st)[5]>.5)&shown&(obs.buttons[:,1:2]>.5)
        light=obs.pixels[:,:,6:12,84:96].mean((2,3))
        receipt=torch.cat((painted,light),1)
        used=torch.where(painted,receipt,q.used)
        done=(q.resumed>.5)&(track[:,2:3]>=1.)&(old[:,D+5:D+6]<1.)
        follow=((q.report>.5)|done)&~(new.spent>.5)
        q=q._replace(talk=talk,report=follow.float(),used=used,
                     resumed=((q.resumed>.5)&~done).float())
        new=new._replace(arm=bind(hold,arm,new.arm),slow=after.reshape_as(new.slow))
        return y,State(*new,q),p._replace(optical=p.optical[:,:44])
