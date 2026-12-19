"""The REPRISE revision. Keep the address until the write decision is known."""
import torch
from torch.nn import functional as F
import salute as s

p=s.p
t=p.t
PREFIX=s.START+s.K


def written(extra):
    opening=extra[:,t.CONTACTS:t.CONTACTS+t.ROWS*t.SITES]
    return opening.reshape(-1,t.ROWS,t.SITES)[:,:,0].clamp(0.,1.)


def confirmed(opened,accepted,before,pending,after):
    """Reassert only a unique, accepted, already populated assignment."""
    existing=before[:,:,0].sum(-1).clamp(0.,1.)
    unchanged=(before==after).flatten(1).all(1,keepdim=True)
    repeats=(pending==before).flatten(2).all(2)
    current=p.amplitude(opened)
    single=(current>0.).sum(1,keepdim=True)==1
    return current*p.amplitude(existing)*single*unchanged*repeats*(accepted>0.)


def accepts(core,key):
    # At a boundary, DEFER R reads the *previous* consequence trace and
    # the initial evidence. Evaluate the same decision function with shared
    # coefficients. No additional predictor or separate memory is fitted.
    draft,head,_,_,_=p.d.extra(key[:,:p.da.BASE])
    recent=key[:,p.da.BASE:p.WIDTH-1]
    score=core.preference(torch.cat((recent,head),1))
    return draft.view(-1,t.ROWS,t.SITES,t.VOCAB),score


class Address(s.Reply):
    disconnect_repeat=False

    def initial(self,n):
        state=super().initial(n)
        return state._replace(lkey=F.pad(state.lkey,(0,t.ROWS)))

    def contact(self,key,now,valid):
        assert self.mode=="late"
        extra,drive,force=p.Spent.contact(self,key[:,:s.START],now,valid)
        before=p.d.memory(key)
        after=extra[:,:t.CONTACTS].reshape_as(before)
        pulse=s.changed(before,after)
        seen=key[:,PREFIX:]
        line=now[:,:1]>.5
        if not self.disconnect_repeat:
            draft,accepted=accepts(self,key)
            pulse=torch.maximum(pulse,confirmed(seen,accepted,before,draft,after))
        seen=torch.where(valid[:,None],torch.where(line,0.,torch.maximum(seen,written(extra))),seen)
        offset=p.z.CUT-t.PREVIOUS
        opening=self.launch.start(extra[:,offset:offset+p.WINDOW])
        held,drive,force=s.reply(key[:,s.START:PREFIX],pulse,opening,extra[:,offset:offset+s.t.WINDOW],
                                 now,valid,drive,force,self.ack)
        return torch.cat((extra,held,seen),1),drive,force


class Restate(s.Salute):
    core_type=Address
