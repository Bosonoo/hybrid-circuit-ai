"""Optional sampled junctions on the same electrical cascade.

These capacitors bridge the legacy symbol clock. They contain no token
IDs, explicit facts, decisions or other model's answers. The only bank
and the only previous key are in charges. There is one transition.
"""
from typing import NamedTuple
import torch
from companion import Circuit,State
from core import Charge
import strobes


class Sample(NamedTuple):
    v2: torch.Tensor
    v3: torch.Tensor
    v4: torch.Tensor
    vo: torch.Tensor
    lread: torch.Tensor


class Shared(NamedTuple):
    charges: Charge
    retina: tuple
    recent: torch.Tensor
    slow: torch.Tensor
    held: torch.Tensor
    contact: Sample


def sample(q):
    return Sample(*(getattr(q,k) for k in Sample._fields))


def connect(mask,values,old):
    return Sample(*(torch.where(mask,x,y) for x,y in zip(values,old,strict=True)))


class Clocked(Circuit):
    def __init__(self,seed):
        super().__init__(seed)
        strobes.isolate(self)

    def initial(self,batch):
        st=super().initial(batch)
        return Shared(*st,sample(st.charges))

    def tick(self,obs,st,text=None,valid=None,cut=False):
        q=st.charges
        # The retained values can only conduct back into the cascade
        # from which they were charged.
        if text is not None:
            assert text.shape==valid.shape==(len(obs.cursor),1)
            q=q._replace(**connect(valid,st.contact,sample(q))._asdict())
        live=State(q,st.retina,st.recent,st.slow,st.held)
        y,new,p=super().tick(obs,live,text,valid,cut)
        contact=st.contact
        if text is not None:
            contact=connect(valid,sample(new.charges),contact)
        return y,Shared(*new,contact),p

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["contact"]=sum(a.shape[1] for a in st.contact)
        return d


class Grounded(Clocked):
    """Remove the direct component of a stale text input while retaining
    its sample and the actual bank read. No cursor or action conditioning.
    """
    def __init__(self,seed):
        super().__init__(seed)
        q=self.core.initial(1)
        self.register_buffer("quiet_input",q.v_in.detach().clone(),persistent=False)
        self.register_buffer("quiet_one",q.v1.detach().clone(),persistent=False)

    def fast(self,q,strobe=None):
        def select(x,ref):
            return ref.expand_as(x) if strobe is None else torch.where(strobe,x,ref)
        return q._replace(v_in=select(q.v_in,self.quiet_input),v1=select(q.v1,self.quiet_one))

    def restore(self,before,after,strobe=None):
        def select(x,y):
            return x if strobe is None else torch.where(strobe,y,x)
        return after._replace(v_in=select(before.v_in,after.v_in),v1=select(before.v1,after.v1))

    def tick(self,obs,st,text=None,valid=None,cut=False):
        gate=valid if text is not None else None
        fast=st._replace(charges=self.fast(st.charges,gate))
        y,out,p=super().tick(obs,fast,text,valid,cut)
        return y,out._replace(charges=self.restore(st.charges,out.charges,gate)),p

    def sequence(self,packets,charge):
        q,lg,top,motor=super().sequence(packets,self.fast(charge))
        return self.restore(charge,q),lg,top,motor
