"""R3SHIFTR. Discharge only the planning field on a confirmed visual shift."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from shift_cell import (Moving,State,TICKS,WAIT,ARRIVE,HOME,OUT,TAGS,checksum)
from shift_world import (scene,STYLES,N,LIMIT)
from shift_exam import cross,load

CODE="R3SHIFTR"
SALTS=(420103,673597)
POWERS=(4,6,8,10,12,16)
LAWS=("live","stuck","literal","isolated",*("p"+str(q) for q in POWERS))


def selected(law,style):
    if law in ("live","stuck"):
        return True
    if law=="literal":
        return style in ("turn","flash")
    if law=="isolated":
        return style in ("still","flash")
    return style in ("turn","sealed")


class Discharge(Moving):
    def __init__(self,cell,law="live"):
        assert law in LAWS
        super().__init__(cell,law if not law.startswith("p") else "live")
        self.left=2.**(-int(law[1:])) if law.startswith("p") else 0.

    def tick(self,state,rgb):
        n,sy,sx,_=rgb.shape
        drive,hold,release=self.light(state,rgb)
        phase=torch.where(release,0,state.phase).add(1).clamp_max(TICKS)
        keep=self.left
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
