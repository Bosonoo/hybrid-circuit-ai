"""PAGEFLIP. A signed current retains a provisional decision for each possible visible page."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from glanceback_cell import Desk,words,line
from keyway_cell import align


def fit(port,examples,ridge):
    x=torch.stack([words(port.encode(np.frombuffer(s.encode("ascii"),np.uint8).astype(np.int16)-32))
                   for s,_ in examples])
    y=x.new_tensor([p for _,p in examples])
    assert x.shape[1]==4097 and y.shape[1]==2
    contact=x.T@torch.linalg.solve(x@x.T+ridge*torch.eye(len(x),dtype=x.dtype),y)
    assert torch.allclose(contact[:,0],-contact[:,1]) and torch.isfinite(contact).all()
    return contact,int(((x@contact)*y>0.).sum())


def indicator(w,rgb):
    if tuple(rgb[8,8])!=(116,76,51):
        return 0
    mark=int(align(w,rgb[14:30,88:96,1][None])[0])
    return mark-(ord("0")-32) if mark in (ord("1")-32,ord("2")-32) else 0


class Navigator(Desk):
    def __init__(self,source,contact,active):
        assert isinstance(source,Desk)
        # Same parameters and no persistent actor object for the donor.
        self.__dict__.update(vars(source))
        self.signal=contact
        self.active_turn=active

    def take(self,rgb,s):
        if s.choice<0:
            nxt=super().take(rgb,s)
            if nxt.choice!=3:
                return nxt
            raw=line(self.w,rgb,68)
            pulse=(words(self.port.encode(raw))@self.signal).tanh()
            extra=torch.cat((pulse,pulse.new_zeros(2))).to(nxt.light)
            stored=torch.cat((nxt.light,extra))
            assert stored.shape==(26,)
            return nxt._replace(light=stored,levels=stored)
        assert s.choice==3 and len(s.light)==26
        view=indicator(self.w,rgb)
        if not view:
            return s._replace(closed=2)
        volts=s.light.clone()
        if not volts[24]:
            turn=bool(self.active_turn and volts[21+view]>0)
            volts[24],volts[25]=view,float(turn)
            s=s._replace(light=volts,levels=volts)
            if turn:
                return s
        elif int(volts[24])==view:
            # Keep pressing the same visible tab through the original motor controller.
            # Repeated observations cannot count as a second view.
            return s
        return super().take(rgb,s)
