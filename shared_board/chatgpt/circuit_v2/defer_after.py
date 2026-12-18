"""DEFER R. Change the time reference for the learned consequence score only."""
import torch
from torch.nn import functional as F
import defer_cell as c

BASE=c.BASE+c.MORE
MORE=c.z.FEATURES+1


def advance(key,now,active,core,trial):
    """The first closing current after an entry starts a new decision trace.

    Native letter currents continue on their usual clock. Nothing is removed
    from the original candidate. Newline still makes the final decision.
    """
    regular=key[:,:BASE]
    old=key[:,BASE:-1]
    lit=key[:,-1:]
    seen=regular[:,-1:]
    line=now[:,0:1].clamp(0.,1.)
    closing=(now@core.ending)[:,None].clamp(0.,1.)*seen
    after=torch.maximum(lit,closing)*(1.-line)
    incoming=(now@core.code)*lit
    future=c.z.propagate(old,incoming,active,line[:,0])
    trail=torch.where(active[:,None],torch.cat((future,after),1),key[:,BASE:])
    light=torch.where(line>.5,old,future)
    return torch.cat((light,trial[6][:,-c.z.WIRES:]),1),trail


class AfterCore(c.DeferredCore):
    def initial(self,n):
        st=super().initial(n)
        return st._replace(lkey=F.pad(st.lkey,(0,MORE)))

    def contact(self,key,now,valid):
        original=key[:,:BASE]
        values=c.trial(original,now,valid,self.code,self.onset,self.ending)
        signal,tail=advance(key,now,valid,self,values)
        score=self.preference(values[6] if self.mode=="early" else signal)
        line=now[:,0:1].clamp(0.,1.)
        extra,drive,force=c.resolve(original,valid,line,values,score,self.mode)
        return torch.cat((extra,tail),1),drive,force


class After(c.Defer):
    core_type=AfterCore


class Earlier(After):
    mode="early"


class Mixed(After):
    mode="sham"


class Commit(After):
    mode="always"


CHOICES={"late":After,"early":Earlier,"sham":Mixed,"always":Commit}
