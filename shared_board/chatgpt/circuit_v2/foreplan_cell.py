"""Frozen timing test. No words, reference labels, stopping rules or branches."""
from typing import NamedTuple
import torch
from cuebookr_cell import LIMIT
from marquee_cell import Activity,advance


class State(NamedTuple):
    voice:Activity
    intent:torch.Tensor


def deposit(current,m):
    return current.evidence(m[:,1:].flatten(1)).tanh()


def begin(reader,current,raw,state,view):
    optics,choice=view
    n=len(raw)
    live=torch.ones(n,dtype=torch.bool)
    language=Activity(state,raw,optics,choice,live.clone(),live,reader.initial(n))
    return State(language,deposit(current,choice))


def coherent(current,piece,intent):
    active=current.activity(piece).tanh()
    return LIMIT*torch.tanh(current.terminal(active*intent)/LIMIT)


def step(clock,reader,current,s,legal,noise,recompute=False):
    v=s.voice
    raw,g,spelling=reader.currents(v.output,v.detected,v.evidence,v.onset,v.pending)
    if recompute:
        output=current.add(v.output,raw,v.evidence,v.onset)
    else:
        x=current.sensory(v.output,v.onset)
        voltage=coherent(current,x,s.intent)
        output=raw.index_add(1,current.columns,voltage)
    assert torch.isfinite(output).all()
    logits=output.masked_fill(~legal,-torch.inf)
    cdf=(logits.double()/.8).softmax(-1).cumsum(-1)
    sampled=(cdf<=noise[:,None]).long().sum(-1)
    assert legal[sampled].all()
    blocked=v.alive & ~legal[output.argmax(-1)]
    sent=torch.where(v.alive,sampled,-1)
    again=advance(clock,reader,v,sent,spelling)
    return State(again,s.intent),sent,blocked,output
