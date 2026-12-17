"""V2BT. Same targets and exposure as BA, one extra negative appearance."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sense_case import random_ink
import presence
import readiness
import rehearse
import surface as ui
import torch


def practice(seed,block,j,batch,device):
    task=presence.quiet_practice(seed,block,j,batch,device)
    point=task.role==ui.POINT
    occurrence=point.long().cumsum(0)+block+j
    noisy=point&(occurrence.remainder(3)==1)
    texture=random_ink(batch,2201001+seed+10000*block+10*j,device)
    cue=torch.where(noisy[:,None,None,None],texture[:,None],task.cue)
    return task._replace(cue=cue)


if __name__=="__main__":
    rehearse.go(loss=readiness.balanced,lr=.003,make=practice)
