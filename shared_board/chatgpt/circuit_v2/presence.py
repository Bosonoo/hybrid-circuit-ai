"""V2BA. Teach the very same point-only action with an empty owner pane."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rehearse
import readiness
import torch
import surface as ui


def restore(task,mask):
    # Undo the little owner glyph by restoring the actual background.
    corner=task.screen.light[:,0,0,:8,:8].float()*(1./255.)
    cue=torch.where(mask[:,None,None,None],corner[:,None],task.cue)
    return task._replace(cue=cue)


def quiet_practice(seed,block,j,batch,device):
    task=rehearse.world_for(seed,block,j,batch,device)
    point=task.role==ui.POINT
    occurrence=point.long().cumsum(0)+block+j
    return restore(task,point&(occurrence.remainder(3)!=0))


if __name__=="__main__":
    rehearse.go(loss=readiness.balanced,lr=.003,make=quiet_practice)
