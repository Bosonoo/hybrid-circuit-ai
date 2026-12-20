"""NOTEPAD. An owner line or a visible file advances the same language state."""
from typing import NamedTuple
import numpy as np
import torch
from torch import nn

from wholeword_cell import (Stream,Region,words,levels,contacts,FEATURE,VALUE,INNER,ROWS,
                          STEPS,CHANNELS,pack)
from bookplate_cell import Visitor,State,read_page
from doorway_cell import THRESHOLD
from keyway_cell import line

FIELD=2*INNER
CONTEXT=FIELD+2
STATE_SIZE=ROWS*VALUE+VALUE+FIELD+2


class Memory(NamedTuple):
    bank:torch.Tensor
    read:torch.Tensor
    speech:torch.Tensor
    index:torch.Tensor
    recent:torch.Tensor


class Current(NamedTuple):
    action:torch.Tensor
    spelling:torch.Tensor
    speak:torch.Tensor


def wrap(prev,part):
    return prev+(tuple(part),)


def split(history):
    return history[:-1],Memory(*history[-1])


class DeskRegion(Region):
    """Single learned adjustment shared by desktop and paper observations."""
    def __init__(self):
        super().__init__("protect")
        self.identity=nn.Linear(2,FEATURE-VALUE,bias=False)
        self.interact=nn.Linear(FIELD+CONTEXT,FIELD)
        self.route=nn.Linear(FIELD,4)
        self.none=nn.Linear(FIELD,1)
        self.null=nn.Parameter(torch.empty(1,VALUE))
        nn.init.normal_(self.null,0.,.04)

    def rest(self,n):
        zero=self.lift.weight.new_zeros
        return Memory(self.initial(n),zero(n,STEPS,CHANNELS),zero(n),
                      torch.zeros(n,dtype=torch.long),zero(n,FIELD))

    def layers(self,pulse,types):
        # Only observed header and absence of visible glyphs. An empty
        # pane has one zero site, never a code indicating a desired word.
        v=pulse.features
        assert types.shape==(len(pulse.mask),2)
        light=self.identity(types)[pulse.sample]
        tap=torch.cat((v[:,:-VALUE]+light,v[:,-VALUE:]),-1)
        field,hold,delta=self.exchange(pulse._replace(features=tap))
        return field[:,0],hold[:,0],delta[:,0]

    def update(self,z,hold,delta,obs,s):
        bank=hold[...,None]*s.bank+delta
        u=torch.cat((z,obs,s.recent),1)
        state=torch.tanh(z+self.interact(u))
        logits=self.route(state)
        gate=self.speak(state)[:,0]
        q=torch.cat((self.ask(state),self.none(state)),1).softmax(-1)
        aux=q[:,-1:]*self.null.tanh()
        v=(torch.bmm(q[:,None,:-1],bank)[:,0]+aux).view(-1,STEPS,CHANNELS)
        return logits,Memory(bank,v,gate,torch.zeros_like(s.index),state)

    def forward(self,pulse,tag,valid):
        n,span=valid.shape
        field,hold,delta=self.layers(pulse,tag.reshape(-1,2))
        field,hold,delta=(x.reshape(n,span,*x.shape[1:]) for x in (field,hold,delta))
        s=self.rest(n)
        samples=[]
        for j in range(span):
            turn=field[:,j],hold[:,j],delta[:,j],tag[:,j]
            action,nxt=self.update(*turn,s)
            live=valid[:,j]
            s=Memory(*(torch.where(live.view(-1,*([1]*(x.ndim-1))),x,y)
                       for x,y in zip(nxt,s,strict=True)))
            samples.append((action,s.read,s.speech))
        return Current(*(torch.stack(x,1) for x in zip(*samples,strict=True)))


def trigger(port,raw,view):
    # Printable currents come from visible glyphs. No parsing of owner intent.
    if not len(raw):
        if not view:
            raise ValueError("no owner text")
        return [7,7],None
    seq,end,target,aux=words(port,raw)
    handoff=[7,*seq,7] if view else [1,*seq,3]
    return handoff,(np.asarray(end)+1,target,aux)


def assemble(voltage,mark,offset,alphabet):
    if mark is None:
        return voltage.new_zeros(1,FEATURE)
    at,target,aux=mark
    return levels(voltage,offset+at,target,aux,alphabet)


class CurrentDesk(nn.Module):
    def __init__(self,body,region,port):
        super().__init__()
        self.body=body
        self.region=region
        self.port=port

    def scan(self,raw,history,view):
        if history:
            parent,s=split(history)
        else:
            parent=self.body.initial(1)
            s=self.region.rest(1)
        ids,mark=trigger(self.port,raw,view)
        x=ids if history else [0,*ids]
        _,tail,v=contacts(self.body,torch.tensor([x]),parent)
        a=assemble(v[0],mark,int(not history),self.region.alphabet)
        data=pack(a,torch.tensor([[len(a)]]))
        tag=torch.tensor([[float(view),float(not len(raw))]])
        fields=self.region.layers(data,tag)
        route,out=self.region.update(*fields,tag,s)
        return route[0].softmax(-1),wrap(tail,out)

    def forward(self,x,history):
        assert tuple(x.shape)==(1,1)
        body,s=split(history)
        base,tail=self.body(x,body)
        st=Stream(tail,s.bank,s.read,s.speech,s.index)
        new=self.region.logits(base[:,-1],st)
        return new[:,None],wrap(tail,s._replace(index=(s.index+1).clamp_max(STEPS)))


class Desk(Visitor):
    def take(self,rgb,s):
        looking=s.choice==3
        raw=read_page(self.w,rgb) if looking else line(self.w,rgb,68)
        if raw is None or (not len(raw) and not looking):
            return s._replace(closed=2)
        levels,history=self.net.scan(raw,s.page.language,looking)
        choice=int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2
        return State(s.page._replace(language=history),levels,choice,int(choice==2),
                     looking,s.first if looking else choice,s.light if looking else levels)

    def propose(self,st,scores):
        # Greedy, exactly as for the isolated spelling measurement. Give a
        # fresh receipt clock to the motor even when no sample is drawn.
        k=int(scores.masked_fill(~self.port.mask,-torch.inf).argmax())
        state=st._replace(rng=st.rng.clone(),memory=st.memory._replace(index=0),pending=k)
        if k==3:
            _,updated=self.net(torch.tensor([[k]]),state.language)
            state=state._replace(language=updated)
        return state
