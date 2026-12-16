"""R3FIELD. Parallel current sinks. No ordered waypoints in the state."""
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit
from field_world import SIDE,SIZE,STEPS,TOUCH,LIFT,DONE,LIMIT

CODE="R3FIELD"
TAGS=tuple(f+"PE"+s for s in "123" for f in "CG")


class State(NamedTuple):
    presence: torch.Tensor
    start: torch.Tensor
    mark: torch.Tensor
    position: torch.Tensor
    last: torch.Tensor
    pressure: torch.Tensor
    running: torch.Tensor


class Field(nn.Module):
    """Site response on a single observation and a separate motor tick."""
    def __init__(self,family):
        super().__init__()
        a,b=(41,29) if family=="C" else (16,11)
        self.optic=nn.Sequential(Unit(family,9,a),nn.Linear(a,2))
        self.wet=nn.Sequential(Unit(family,5,b),nn.Linear(b,1))
        self.release=nn.Parameter(torch.tensor(.0))
        self.inhibition=nn.Parameter(torch.tensor(.2))
        self.lift=nn.Parameter(torch.tensor(-.1))
        self.register_buffer("offset",torch.tensor(STEPS))
        self.register_buffer("command",torch.tensor(STEPS+((0,0),)*3))
        self.register_buffer("grid",torch.tensor([(x,y) for y in range(SIDE) for x in range(SIDE)]))
        self.register_buffer("diag",self.offset.abs().sum(1).eq(2).float())

    def activate(self,photo,position):
        n=len(photo)
        v=F.unfold(photo[:,None],3,padding=1).transpose(1,2)
        ink,seed=self.optic(v).sigmoid().unbind(-1)
        running=torch.ones(n,dtype=torch.bool,device=photo.device)
        return State(ink,seed,ink.new_zeros(n,SIZE),position.clone(),
                     torch.zeros_like(position),~running,running)

    def charge(self,ink,marked):
        # Opening a learned shunt at a visited location. The sensed
        # voltages survive. Only the effective drive changes with marks.
        return ink*(1.-self.inhibition.sigmoid()*marked)

    def moving(self,charge,marked,heading):
        n=len(charge)
        proj=(heading.float() @ self.offset.float().T)*.5
        spike=torch.stack((charge,marked,self.diag.expand(n,-1),
                            proj,proj.abs()),-1)
        actions=self.wet(spike).squeeze(-1)
        return torch.cat([actions,self.lift.expand(n,1)],-1)

    def approach(self,st,current,pool=False):
        # Competition at sites vs shorting them together by direction.
        active=current.amax(1)>self.release.sigmoid()
        signals=current*(1.+st.start)
        if pool:
            delta=(self.grid[None]-st.position[:,None]).sign()
            compass=(delta+1)[:,:,0]+3*(delta+1)[:,:,1]
            value=signals.new_zeros(len(signals),9)
            value.scatter_add_(1,compass,signals)
            pick=value.argmax(-1)
            step=torch.stack([pick%3-1,pick//3-1],1)
        else:
            pixel=self.grid.index_select(0,signals.argmax(-1))
            step=(pixel-st.position).sign()
        direction=(step[:,None]==self.command[:9]).all(-1).long().argmax(1)
        return torch.where(active,direction,DONE)

    def step(self,st,mode="normal"):
        current=(st.presence if mode=="erase" else self.charge(st.presence,st.mark))
        up=self.approach(st,current,mode=="pool")
        p=st.position[:,None]+self.offset
        safe=(p>=0).all(-1)&(p<SIDE).all(-1)
        xy=p.clamp(0,SIDE-1)
        addr=xy[:,:,1]*SIDE+xy[:,:,0]
        own=st.mark.gather(1,addr)*safe
        q=current.gather(1,addr)*safe
        raw=self.moving(q,own,st.last)
        down=raw.argmax(-1)
        down=torch.where(down.eq(8),LIFT,down)
        # Opposing pressure states drive different motor terminals.
        action=torch.where(st.pressure,down,up)
        code=torch.where(st.running,action,DONE)
        return code,self.apply_action(st,code)

    def apply_action(self,st,code):
        pressure=(st.pressure | code.eq(TOUCH)) & code.ne(LIFT) & code.ne(DONE)
        aim=(st.position+self.command.index_select(0,code)).clamp(0,SIDE-1)
        addr=(aim[:,1]*SIDE+aim[:,0])[:,None]
        wet=st.mark.scatter(1,addr,torch.maximum(st.mark.gather(1,addr),pressure.float()[:,None]))
        return State(st.presence,st.start,wet,aim,aim-st.position,pressure,code.ne(DONE))

    def forward(self,patch,marked,last):
        # Training only. Each set contains eight neighbours and the
        # agent's centre. Pressure labels never arrive during an exam.
        signal=self.optic(patch)
        charge=self.charge(signal[...,0].sigmoid(),marked)
        move=self.moving(charge[:,:8],marked[:,:8],last)
        return signal,10.*(charge-self.release.sigmoid()),move


def number(model):
    return sum(p.numel() for p in model.parameters())
