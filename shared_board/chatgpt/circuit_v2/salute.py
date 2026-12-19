"""Carry the address of an actual write through a learned acknowledgement.

The six signed charges live inside lkey, after the existing six requests.
Everything up to the read gate is causal. No statement type, question tag,
spelling boundary, example index or target is an input at run time.
"""
import torch
from torch.nn import functional as F
from reconnect import Relink
import tether as t

p=t.p
K=t.K
START=p.WIDTH+K


def changed(previous,updated):
    # A unique changed row must also contain a recognisable first contact.
    # Even at a boundary, an empty or uncertain write cannot name a subject.
    delta=(previous-updated).abs().sum((2,3)).clamp(0.,1.)
    mass=updated[:,:,0].sum(2).clamp(0.,1.)
    level=p.amplitude(torch.minimum(delta,mass))
    return level*((level>0.).sum(1,keepdim=True)==1)


def reply(held,pulse,opening,trace,now,valid,drive,force,head):
    live=valid[:,None]
    line=now[:,:1]>.5
    # Positive for waiting, negative for speaking, zero after use.
    waiting=held.amax(1,keepdim=True)>0.
    launch=waiting&(opening>.6)
    signed=torch.where(launch,-held,held)
    note,level=head(signed,trace,force)
    level=level*(live&~line)
    speaking=signed.amin(1,keepdim=True)<0.
    after=torch.where(speaking&(level<=0.),0.,signed)
    carry=torch.where(live,torch.where(line,pulse,after),held)
    return carry,torch.where(level>0.,note,drive),force+level


class Reply(p.Spent):
    def __init__(self,seed,mode):
        super().__init__(seed,mode)
        self.ack=t.Sustain()

    def initial(self,n):
        state=super().initial(n)
        return state._replace(lkey=F.pad(state.lkey,(0,K)))

    def contact(self,key,now,valid):
        extra,drive,force=super().contact(key[:,:START],now,valid)
        previous=p.d.memory(key)
        updated=extra[:,:p.t.CONTACTS].reshape_as(previous)
        pulse=changed(previous,updated)
        loc=p.z.CUT-p.t.PREVIOUS
        opening=self.launch.start(extra[:,loc:loc+p.WINDOW])
        held,drive,force=reply(key[:,START:],pulse,opening,extra[:,loc:loc+t.WINDOW],
                               now,valid,drive,force,self.ack)
        return torch.cat((extra,held),1),drive,force


class Salute(Relink):
    core_type=Reply
