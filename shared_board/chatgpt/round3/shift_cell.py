"""R3SHIFT. One autonomous field after a sensory interruption."""
from pathlib import Path
import sys
from typing import NamedTuple

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_world import VECTORS,WAIT,ARRIVE
from flood_fit import Field,TICKS,OUT,HOME,checksum

CODE="R3SHIFT"
TAGS=tuple(f+"S"+s for s in "123" for f in "CG")
LAWS=("live","cold","stuck","literal","isolated")


class State(NamedTuple):
    voltage: torch.Tensor
    plan: torch.Tensor
    previous: torch.Tensor
    drive: torch.Tensor
    phase: torch.Tensor
    position: torch.Tensor


class Moving:
    def __init__(self,cell,law="live"):
        assert law in LAWS
        self.cell=cell
        self.law=law
        dev=next(cell.parameters()).device
        self.arrows=torch.tensor((*VECTORS,(0,0),(0,0)),device=dev)

    def start(self,rgb,position):
        n=len(rgb)
        assert rgb.ndim==4 and rgb.size(-1)==3 and position.shape==(n,2)
        wait=torch.full_like(rgb[...,0],WAIT,dtype=torch.long)
        phase=position.new_zeros(n)
        return State(self.cell.initial(rgb),wait,rgb,rgb,phase,position)

    def light(self,state,rgb):
        # A large first change holds the output. If consecutive samples
        # agree, charge the new sensor sites and issue a common pulse.
        changed=(rgb-state.drive).abs().amax(-1)>.20
        repeat=(rgb-state.previous).abs().amax(-1)<.16
        confirm=changed&repeat
        hold=(changed&~repeat).any((1,2))
        accepted=~changed|repeat
        if self.law in ("literal","stuck"):
            confirm=changed
            hold=torch.zeros_like(hold)
            accepted=torch.ones_like(accepted)
        drive=torch.where(accepted[...,None],rgb,state.drive)
        release=confirm.any((1,2))&(self.law!="stuck")
        return drive,hold,release

    def tick(self,state,rgb):
        n,sy,sx,_=rgb.shape
        drive,hold,release=self.light(state,rgb)
        phase=torch.where(release,0,state.phase).add(1).clamp_max(TICKS)
        keep=0. if self.law=="cold" else 1./16.
        voltage=torch.where(release[:,None,None,None],keep*state.voltage,state.voltage)
        mode="cut" if self.law=="isolated" else None
        voltage=self.cell.step(drive,voltage,mode)
        decision=self.cell.direction(voltage).argmax(-1)
        plan=torch.where(release[:,None,None],WAIT,state.plan)
        plan=torch.where(plan.eq(WAIT)&phase[:,None,None].ge(TICKS),decision,plan)
        # This is the only policy output. No other route reader.
        x,y=state.position.unbind(-1)
        proposal=plan[torch.arange(n,device=rgb.device),y.clamp(0,sy-1),x.clamp(0,sx-1)]
        action=torch.where(hold,WAIT,proposal)
        position=state.position+self.arrows[action]
        return State(voltage,plan,rgb,drive,phase,position),action,release,hold
