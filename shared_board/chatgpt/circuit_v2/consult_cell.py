"""One current from provisional spelling back to the learned menu decision."""
import torch
from torch import nn
from notepad_cell import (CurrentDesk,split,wrap,FIELD,STEPS,CHANNELS,trigger,contacts,
                          assemble,pack)
from consult_cases import METHODS

WIDTH=32
GAP=24.
SIZE=FIELD+2+STEPS


def strength(read):
    assert read.shape[1:]==(STEPS,CHANNELS)
    return read.square().mean(-1)


def join_recent(memory,tags,activity):
    return torch.cat((memory.recent,tags,activity*5.),dim=-1)


def currents(desk,raw,h,view):
    if h:
        parent,s=split(h)
    else:
        parent=desk.body.initial(1)
        s=desk.region.rest(1)
    ids,mark=trigger(desk.port,raw,view)
    x=ids if h else [0,*ids]
    _,tail,v=contacts(desk.body,torch.tensor([x]),parent)
    a=assemble(v[0],mark,int(not h),desk.region.alphabet)
    data=pack(a,torch.tensor([[len(a)]]))
    tags=torch.tensor([[float(view),float(not len(raw))]])
    fields=desk.region.layers(data,tags)
    old,m=desk.region.update(*fields,tags,s)
    return (old,wrap(tail,m),join_recent(m,tags,strength(s.read)),
            join_recent(m,tags,strength(m.read)))


class ReturnPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.direction=nn.Linear(SIZE,WIDTH)
        self.contact=nn.Linear(WIDTH,4)
        nn.init.zeros_(self.contact.weight)
        nn.init.zeros_(self.contact.bias)

    def forward(self,x,old):
        influence=self.contact(self.direction(x).tanh())
        return old+GAP*(influence/GAP).tanh()


class Consult(CurrentDesk):
    def __init__(self,model,link,mode):
        super().__init__(model.body,model.region,model.port)
        assert mode in METHODS
        self.mode=mode
        self.link=link

    def scan(self,raw,history,view):
        old,h,previous,current=currents(self,raw,history,view)
        values=previous if self.mode=="delayed" else current
        scores=self.link(values,old)
        return scores[0].softmax(-1),h


def mixed(history,mode,partner=None):
    parent,m=split(history)
    if mode=="normal":
        return history
    if mode=="erased":
        bank=torch.zeros_like(m.bank)
    elif mode=="weak":
        bank=.22*m.bank
    else:
        assert mode in ("shared","half")
        _,p=split(partner)
        x=.75 if mode=="shared" else .5
        bank=(1.-x)*m.bank+x*p.bank
    return wrap(parent,m._replace(bank=bank))
