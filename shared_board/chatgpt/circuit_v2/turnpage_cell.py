"""TURNPAGE. Give control back to the writer when stop wins on the page."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from marginaliar_release import Release,RELEASE


def retain(v):
    """Compare unmasked internal voltages, keeping ties. No text lookup."""
    assert v.ndim==3 and v.shape[-1]>4 and torch.isfinite(v).all()
    rival=torch.maximum(v[:,:,:3].amax(2),v[:,:,4:].amax(2))
    ended=v[:,:,3]>rival
    return ~ended.cummax(1).values


def handback(seen,currents):
    """Mask the transient spelling only. Long-lived page contacts are untouched."""
    filled=seen.level.gt(0.)
    logits,_=currents(seen)
    keep=retain(logits) | ~filled[:,None]
    word=torch.where(keep[:,:,None],seen.value,torch.zeros_like(seen.value))
    level=seen.level*keep[:,0]
    return seen._replace(value=word,level=level)


class Return(Release):
    def attend(self,bank,cue):
        return handback(super().attend(bank,cue),self.currents)
