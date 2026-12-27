"""REMNANTR. Adjust a frozen Refrain bank in ordinary one-piece evaluation only."""
from types import MethodType
import torch
from refrain_cell import Refrain

MODES=("covered","long","shift")
WIDTH=128
VALUES=28197+(WIDTH-32)*Refrain.lines


def visible(active):
    """Mask indicating the most recent 32 *active* positions. One tick only."""
    assert active.ndim==3 and active.size(1)==1 and active.size(2)==129
    return active & (active.flip(-1).long().cumsum(-1).flip(-1)<=32)


def cover(self,v,bank,lag,active):
    recent=visible(active)
    # One current pulse and at most the last 32 prior pulses, in original order.
    return Refrain.read(self,v,bank[:,-33:].contiguous(),lag,recent[:,:,-33:].contiguous())


def displaced(bank,active):
    """Rotate old live values but preserve keys, delays, availability, and storage.

    On one tick, eligible rows are contiguous, including the newest row if
    the tick stores something. Use their actual start and length per history.
    """
    old=(active & ~visible(active))[:,0,:]
    width=old.long().sum(1,keepdim=True)
    first=old.long().argmax(1,keepdim=True)
    idx=torch.arange(bank.size(1),device=bank.device).view(1,-1)
    alt=first+torch.remainder(idx-first+(width>>1),width.clamp_min(1))
    pick=torch.where(old,alt,idx)
    prefix,spelling=bank.split((Refrain.key_width+Refrain.lag_width,Refrain.echo_width),-1)
    return torch.cat((prefix,spelling.gather(1,pick.unsqueeze(-1).expand_as(spelling))),-1)


def shift(self,v,bank,lag,active):
    return Refrain.read(self,v,displaced(bank,active),lag,active)


def change(net,mode):
    bank=net.base
    assert type(bank)is Refrain and bank.slots==32 and bank.cycles==1
    assert not bank.silent and not bank.fast and net.goal.mode=="fade"
    assert mode in MODES and VALUES==46629
    def size():return sum(x.numel()for group in net.initial(1)for x in group)
    assert size()==28197
    bank.slots=WIDTH
    if mode!="long":
        bank.read=MethodType({"covered":cover,"shift":shift}[mode],bank)
    assert size()==VALUES
