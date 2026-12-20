"""Write one piece at a time from the existing reader. No text argument."""
from typing import NamedTuple
import numpy as np
import torch
from penname_cell import State,STEPS,LIMIT,letter


class Writing(NamedTuple):
    page:tuple
    nib:State=State()


def desired(actor,page):
    if page.pending==3:
        return None
    assert page.pending>=8 and not page.fault
    return int(actor.port.output[page.pending][page.memory.index])


def step(actor,outlet,frame,s):
    """One RGB sample. The letter clock discharges one drive per cycle."""
    page,nib=s
    c=desired(actor,page)
    if nib.failed:
        return np.zeros(3,np.float32),s
    action,next_nib=outlet.tick(frame,nib,c)
    if next_nib.slot!=nib.slot and not next_nib.failed:
        assert c is not None and nib.beat==STEPS-1 and next_nib.slot==nib.slot+1
        p=page.memory
        if p.index+1<len(actor.port.output[page.pending]):
            page=page._replace(memory=p._replace(index=p.index+1))
        else:
            val,h=actor.net(torch.tensor([[page.pending]]),page.language)
            page=actor.propose(page._replace(language=h),val[0,-1])
    return action,Writing(page,next_nib)
