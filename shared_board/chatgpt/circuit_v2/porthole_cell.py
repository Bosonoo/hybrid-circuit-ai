"""One RGB observation and one three-voltage output per clock.

Inference depends on the observed frame, the fixed optical apparatus and the
previous voltages. Field competition and the clipping of speed are assumptions.
The receiver never receives cue, surface, rectangle, or cursor metadata.
"""
from typing import NamedTuple
import numpy as np
from porthole_light import see,features,CENTRES


class Charge(NamedTuple):
    field: np.ndarray
    active: float
    body: np.ndarray


def bounded(x):
    return 1./(1.+np.exp(np.clip(-x,-35.,35.)))


def unit(x):
    return x/np.maximum(1e-6,np.sqrt(np.square(x).sum(-1,keepdims=True)))


def match(params,cue,field):
    a=unit(cue@params["cue.weight"].T)
    b=unit(field@params["field.weight"].T)
    return 18*(b*a[...,None,:]).sum(-1)


def advance(params,kind,obs,old):
    if kind=="rc":
        together=np.concatenate([obs,old],axis=-1)
        k,q=np.split(together@params["cell.weight"].T+params["cell.bias"],2,-1)
        v=old+bounded(k)*(np.tanh(q)-old)
    elif kind=="gru":
        x=obs@params["cell.weight_ih"].T+params["cell.bias_ih"]
        h=old@params["cell.weight_hh"].T+params["cell.bias_hh"]
        r,z,n=np.split(x,3,-1)
        a,b,c=np.split(h,3,-1)
        gate=bounded(z+b)
        v=gate*old+(1.-gate)*np.tanh(n+bounded(r+a)*c)
    else:
        raise ValueError(kind)
    raw=v@params["out.weight"].T+params["out.bias"]
    movement=np.tanh(raw[...,:2])
    movement/=np.maximum(1.,np.linalg.norm(movement,axis=-1,keepdims=True))
    return np.concatenate([movement*6.,bounded(raw[...,2:])],-1),v


class Controller:
    def __init__(self,params,kind):
        self.params=params
        self.kind=kind

    def initial(self):
        return Charge(np.zeros(len(CENTRES),np.float32),0.,
                      np.zeros(self.params["out.weight"].shape[-1],np.float32))

    def tick(self,rgb,prev):
        view=see(rgb)
        drive=match(self.params,view.cue,view.field)
        old=prev.active*.998
        value=old*prev.field+(1.-old)*drive
        # Compete using joint spatial positions. Never aim between two keys.
        pos=CENTRES[int(np.argmax(value))]
        signal=features(pos-view.position,view.pressed)
        command,v=advance(self.params,self.kind,signal,prev.body)
        # Sensory silence from an invisible cue or a missing cursor. This
        # is part of the optical prior, counted separately by the evaluator.
        gate=float(view.pressed>=0 and np.linalg.norm(view.cue)>.1)
        return command*gate,Charge(value,1.,v),gate
