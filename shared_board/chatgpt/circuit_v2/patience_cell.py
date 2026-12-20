"""One adjustable stop voltage on a frozen visual memory.

There is no counterfactual, question, or label on the deployment path.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F

from parcel_cell import State
from nickname_cell import Legend,impressions,section,shift

N=16


def relax(old,x,y):
    gain=(x@x.T).sum(-1).amax().clamp_min(1.)
    mismatch=y.T-old@x.T
    for cycles in range(1,N+1):
        old=old+mismatch@x/gain
        mismatch=y.T-old@x.T
        yield cycles,old,float(mismatch.norm(dim=0).amax())


def incident(agent,state,rgb):
    raw,indices=impressions(agent.w,rgb)
    if indices.min()<0 or indices.max()>=26:
        raise ValueError("spelling")
    x=F.one_hot(indices.long(),32).float().flatten(1)/math.sqrt(3.)
    light=agent.core.eye
    y=F.normalize(F.softplus(light.key(F.silu(light.field(raw)))[:,:8]),dim=1,eps=1e-6)
    old=section(state.bank,agent.n)
    return old,x,y


def commit(current,n,old,updated):
    bank=shift(current.bank,n,updated[None]-old)
    return State(current.slow,bank,current.commits+1.)


class Adaptive(Legend):
    def __init__(self,root,form,seed,model,threshold):
        super().__init__(root,form,seed,model,4)
        if not 0<=threshold<=1.5:
            raise ValueError("threshold")
        self.threshold=threshold

    def link(self,rgb,s):
        if s.role.commits.item()<=2:
            return super().link(rgb,s)
        samples=rgb[92:180,80:720,1].reshape(22,4,160,4).sum((1,3),dtype=np.uint16)
        fresh=min(3,s.steady+1) if np.array_equal(s.prior,samples) else 1
        s=s._replace(prior=samples,steady=fresh)
        if fresh<3 or np.array_equal(samples,s.seen):
            return s
        try:
            old,x,y=incident(self,s.role,rgb)
        except ValueError:
            return s._replace(fault=6)
        for _,updated,error in relax(old[0],x,y):
            if error<=self.threshold:
                break
        return s._replace(role=commit(s.role,self.n,old,updated),seen=samples)
