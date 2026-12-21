"""INVITER. The permission and source decisions share the same numerical state."""
import copy
import torch
from hesitate_cell import Calibrated,sense,CHARGES
from notepad_cell import FIELD
from invite_cell import LENGTH,V,Lights


def split_again(route,scope,ready):
    # Rotate within the two answer contacts. The shared strength of those
    # contacts, as well as Write and Wait, cannot increase here.
    w,c,q,f=route.unbind(-1)
    use=(scope.sigmoid()*2.-1.).clamp_min(0.)
    mass=c+f
    return torch.stack((w,torch.lerp(c,mass*ready.sigmoid(),use),
                        q,torch.lerp(f,mass*(-ready).sigmoid(),use)),1)


def capture(net,raw,h,page):
    signal,later=sense(net,raw,h,page)
    menu,_,ready=net.compass(signal)
    context=signal.context
    tags=torch.cat((context[:,FIELD:FIELD+2*CHARGES],context[:,-2:]),1)
    ids=list(net.port.encode(raw)) if len(raw) else []
    assert len(ids)<=LENGTH and all(0<u<V for u in ids)
    pieces=torch.zeros(1,LENGTH,dtype=torch.long)
    pieces[0,:len(ids)]=torch.tensor(ids,dtype=torch.long)
    return Lights(menu,tags,pieces),later,ready


class Decision(Calibrated):
    def __init__(self,parent,field,release):
        super().__init__(parent,parent.compass)
        self.invitation=field
        self.independent=release

    def scan(self,raw,h,view):
        x,later,ready=capture(self,raw,h,view)
        y,scope,_=self.invitation(x)
        out=split_again(y,scope,ready) if self.independent else y
        return out[0],later


def attach(parent,field,release):
    from relevance_fit import Retina
    desk=copy.copy(parent.desk)
    desk.net=Decision(parent.net,field,release).eval().requires_grad_(False)
    return Retina(desk,True)
