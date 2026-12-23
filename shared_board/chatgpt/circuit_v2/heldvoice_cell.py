"""HELDVOICE. One evolving author, with a bounded intention and no external text store.

Direct piece-level diagnostic. The caller schedules owner turns and an
opportunity to answer. Committed memory is not modified by interventions.
"""
from typing import NamedTuple
import torch
import numpy as np
from marquee_cell import Activity,advance
from foreplan_cell import deposit,coherent
from penrest_cell import padded,VOLTS


class Binding(NamedTuple):
    optic:torch.Tensor
    contact:torch.Tensor
    intent:torch.Tensor
    live:torch.Tensor


def deposit_view(view,current):
    optic,choice=view
    return Binding(optic,choice,deposit(current,choice),optic.new_ones(len(choice)))


def observe(sensor,reader,current,onset,messages):
    turns=[sensor.encode(text)for text in messages]
    assert all(turns)
    codes=[t.pieces[2:-2]for t in turns]
    x=torch.from_numpy(np.stack([t.contacts for t in turns]))
    r=torch.from_numpy(np.stack([t.lag for t in turns]))
    pulses=onset(padded(codes),True).softmax(-1)
    return deposit_view(reader.gather(x,r),current),pulses,codes


def update(prior,candidate,charges):
    assert len(candidate[0])==len(charges)and charges.shape[1]==3
    keep,write,clear=charges.unbind(-1)
    def choose(old,v):
        shape=(len(write),)+(1,)*(v.ndim-1)
        source=v*write.reshape(shape)
        if old is None:return source
        return old*keep.reshape(shape)+source
    return Binding(*(choose(None if prior is None else prior[j],v)for j,v in enumerate(candidate)))


def initial(reader,raw,state,m):
    alive=torch.ones(len(raw),dtype=torch.bool)
    return Activity(state,raw,m.optic,m.contact,alive.clone(),alive,reader.initial(len(raw)))


def proposal(reader,current,s,m,method):
    late,_,active=reader.currents(s.output,s.detected,s.evidence,s.onset,s.pending)
    if method=="naked":return s.output,active
    if method=="continuous":
        z=current.add(s.output,late,s.evidence,s.onset)
    else:
        x=current.sensory(s.output,s.onset)
        extra=coherent(current,x,m.intent)
        z=late.index_add(1,current.columns,extra)
    z[:,3]+=VOLTS*torch.relu(1.-2.*m.live)*s.onset.float()
    return z,active


def generate(clock,reader,current,mask,dice,start,state,m,method):
    """Identical sampler for every control. No future words or case data."""
    s=initial(reader,start,state,m)
    tape=[]
    bad=[]
    for j,noise in enumerate(dice):
        if not s.alive.any():break
        y,active=proposal(reader,current,s,m,method)
        assert torch.isfinite(y).all()
        z=y.masked_fill(~mask,-torch.inf)
        cdf=(z.double()/.8).softmax(-1).cumsum(-1)
        sampled=(cdf<=noise[:,None]).long().sum(-1)
        assert mask[sampled].all()
        if j==0:
            plain=(y.double()/.8).softmax(-1)
            # Identical draw without the legal-piece mask, before host action.
            raw=(plain.cumsum(-1)<=noise[:,None]).long().sum(-1)
            probs=plain[:,3]
            best=y.argmax(-1)
        sent=torch.where(s.alive,sampled,-1)
        tape.append(sent)
        bad.append(s.alive&~mask[y.argmax(-1)])
        s=advance(clock,reader,s,sent,active)
    return s,dict(ids=[[v for v in row if v>=0]for row in torch.stack(tape,1).tolist()],
             bad=torch.stack(bad,1).sum(1).tolist(),raw=raw.tolist(),high=best.tolist(),stop=probs.tolist())
