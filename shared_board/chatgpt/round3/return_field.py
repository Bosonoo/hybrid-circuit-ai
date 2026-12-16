"""R3FIELDR. Damped local propagation through self-made contacts."""
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from field_cell import Field, State, SIDE, SIZE, TOUCH, DONE, LIFT

SETTLE=24
RHO=.92


class Trail(NamedTuple):
    presence: torch.Tensor
    start: torch.Tensor
    mark: torch.Tensor
    position: torch.Tensor
    last: torch.Tensor
    pressure: torch.Tensor
    running: torch.Tensor
    first: torch.Tensor


def spread(source,wet,steps):
    """No geometry labels, wavefront queue, object IDs or ordered stack."""
    a=source.view(-1,1,SIDE,SIDE)
    links=wet.view_as(a)
    v=a
    for _ in range(steps):
        v=torch.maximum(a,RHO*links*F.max_pool2d(v,3,1,1))
    return v.view(-1,SIZE)


class Branch(Field):
    def activate(self,photo,position,mode="normal"):
        light=photo if mode=="soft" else (6.*(photo-.5)+.5).clamp(0,1)
        if mode=="flat":
            # No learned response or position preference in this control.
            z=light.flatten(1).new_zeros((len(light),SIZE))
            active=torch.ones(len(photo),dtype=torch.bool,device=photo.device)
            start=State(light.flatten(1),z,z,position.clone(),torch.zeros_like(position),~active,active)
        else:
            start=super().activate(light,position)
        return Trail(*start,position.clone())

    def step(self,st,mode="normal"):
        flat=mode=="flat"
        if flat:
            q=st.presence*(1-st.mark)
            cutoff=.5
        else:
            q=st.presence if mode=="erase" else self.charge(st.presence,st.mark)
            cutoff=self.release.sigmoid()
        new=q>cutoff
        ready=q*new
        if flat:
            pixel=self.grid.index_select(0,ready.argmax(1))
            d=(pixel-st.position).sign()
            motor=(d[:,None]==self.command[:9]).all(-1).long().argmax(1)
            up=torch.where(new.any(1),motor,DONE)
        else:
            up=self.approach(st,ready,mode=="pool")

        p=st.position[:,None]+self.offset
        safe=(p>=0).all(-1)&(p<SIDE).all(-1)
        xy=p.clamp(0,SIDE-1)
        addr=xy[:,:,1]*SIDE+xy[:,:,0]
        own=st.mark.gather(1,addr)*safe
        active=new.gather(1,addr)&safe
        if flat:
            strength=active.float()*2.
        else:
            learned=self.moving(q.gather(1,addr)*safe,own,st.last)
            strength=active*(2.+torch.sigmoid(.25*(learned[:,:8]-learned[:,8:])))
        distance={"local":0,"brief":4}.get(mode,SETTLE)
        # A settling operation is needed only at a possible dead end.
        # This shortcut changes no active direction and stores no queue.
        need=(~active.any(1))&st.pressure&st.running
        if distance and need.any():
            waves=spread(new.float(),st.mark,distance)
            inward=waves.gather(1,addr)*own*need[:,None]
            strength=torch.maximum(strength,inward)
        if mode!="gap":
            near=(p==st.first[:,None]).all(-1)
            strength=torch.maximum(strength,.01*near.float())
        # Range of the rails at a terminal is 2..3 fresh, .92^24..1
        # back along a branch, .01 home within one step, .005 release.
        choice=torch.cat([strength,strength.new_full((len(p),1),.005)],1).argmax(-1)
        down=torch.where(choice.eq(8),LIFT,choice)
        action=torch.where(st.pressure,down,up)
        code=torch.where(st.running,action,DONE)
        first=torch.where(code.eq(TOUCH)[:,None],st.position,st.first)
        return code,Trail(*super().apply_action(st,code),first)
