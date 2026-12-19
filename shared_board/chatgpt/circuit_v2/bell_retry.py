"""Two local contacts can bridge a single key conflict. No policy outside the tick."""
import torch
from torch.nn import functional as F
import bell
from round_trip import RoundTrip
from width import Loaded


def arbitrate(edge,left,prior,permit):
    """Use the more overdue pulse first, clearing any debt after one tick."""
    active=permit[:,None]
    duel=edge.all(dim=1,keepdim=True)
    earlier=F.one_hot(left.argmin(1),num_classes=2).bool()
    reserved=prior>.5
    occupied=reserved.any(dim=1,keepdim=True)
    waiting=active & duel & ~earlier & ~occupied
    emit=active & torch.where(occupied,reserved,edge & ~waiting)
    return emit,waiting.to(prior)


class Retry(bell.Bell):
    def initial(self,n):
        st=super().initial(n)
        return st._replace(timing=F.pad(st.timing,(0,2)))

    def dimensions(self,state):
        result=super().dimensions(state)
        result["state"]["timing"]=bell.SIZE+2
        return result

    def transition(self,obs,st,text=None,valid=None,cut=False):
        y,base,packet=RoundTrip.tick(self,obs,Loaded(*st[:-1]),text,valid,cut)
        x,owner=bell.lamp(obs)
        recent,held=st.timing.split((bell.SIZE,2),1)
        current,trace=bell.update(recent,x,owner,self.bell_map,self.bell_rate,self.bell_levels,self.bell_sense,self.kind)
        emitted,future=arbitrate(trace.requested,trace.values[:,1:3],held,owner)
        keys=y.keys.clone()
        keys[:,1:3]=torch.maximum(keys[:,1:3],emitted.to(keys))
        next_state=bell.Timed(*base,torch.cat((current,future),1))
        return y._replace(keys=keys),next_state,packet,trace


class Matched(Retry):
    kind="compensated"


class Nominal(Retry):
    kind="nominal"


CHOICES={"charge":Retry,"nominal":Nominal,"compensated":Matched}
