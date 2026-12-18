"""A short prior-pressure trace on the same initiation circuit."""
from collections import namedtuple

import torch
from desk import currents
from local_order import Deliberate
from mature import Live
from steady import Stability,Stable,Pupil,gain,regulate

Mark=namedtuple("Mark",Stable._fields+("preceding",))
Return=namedtuple("Return",Live._fields+("preceding",))


def contact(requested,observed,eligible,prior,attenuation):
    out=regulate(observed,requested,attenuation,eligible)
    driving=requested[:,:2]
    new=(observed[:,:2]<.5)&eligible
    ceiling=prior.amin(1)
    response=torch.where(new,torch.minimum(out[:,:2],ceiling),driving)
    trace=torch.stack((prior[:,1],driving),1)*eligible[:,:,None]
    return torch.cat((response,out[:,2:]),1),trace


class Sustain(Stability):
    def initial(self,batch):
        s=super(Stability,self).initial(batch)
        v=s.held.new_zeros(batch,1)
        return self.state_type(*s,v,v.new_zeros(batch,2,2))

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["recent_pressure"]=4
        return d

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,s,p=super(Stability,self).tick(obs,st,text,valid,cut)
        speed=obs.displacement.norm(dim=1,keepdim=True)
        attenuation=gain(st.velocity,speed,self.settle)
        eligible=(st.arm.routing>.5)&(currents(s)[5]>.5)
        pressure,recent=contact(y.pressure,obs.buttons,eligible,st.preceding,attenuation)
        out=y if cut else y._replace(pressure=pressure)
        return out,self.state_type(*s,speed,recent),p


class Patient(Sustain,Pupil):
    state_type=Mark


class Brush(Sustain,Deliberate,Pupil):
    state_type=Return
