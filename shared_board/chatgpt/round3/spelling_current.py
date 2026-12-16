"""R3Z. One spelling pulse in the same v1.1 reply.

The sensory pulse admitting a new word to the selected context also
charges a short row of conductances in that context. The old voltages
control the release current. No complete candidate reply is constructed.
"""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic_release import Renew,weights,router,load
from topic import TERM,COPY,ABC,encode,render,tokens,Unit

SLOTS=8
POSITIONS=14
CHANNELS=54
INPUTS=3*65+4
WIDTHS={"C":44,"G":37}
CODE="R3Z"


def spelling(raw,selected):
    """One title-case position, up to eleven later ones and two boundaries."""
    entries=tokens(raw)
    order=torch.arange(len(entries),device=entries.device)
    word=entries[order,selected.clamp_max(TERM-1)]
    n=(word!=0).sum(1,keepdim=True)
    pos=torch.arange(POSITIONS,device=word.device)[None,:]
    a=(F.pad(word,(0,2))-ABC["a"])%26+26*pos.ne(0)
    a=torch.where(pos>=n,52+pos.eq(n+1).long(),a)
    # Empty trailing positions have no conductance. The end markers are
    # two new channels whose connections to output letters must be learned.
    valid=(pos<=n+1) & n.gt(0) & selected[:,None].ne(TERM)
    return (a.unsqueeze(-1)==torch.arange(CHANNELS,device=word.device)).float()*valid[...,None]


def signals(x,volts,prob,prior,enable):
    one=x[:,None]==torch.arange(65,device=x.device)
    trace=.62*prior+.38*one
    trace=torch.where(enable[:,None],trace,0.)
    kind=torch.stack((prob[:,2:28].sum(-1),prob[:,28:54].sum(-1),
                      prob[:,0],prob[:,1]),1)
    u=torch.cat((volts*2.-1.,one.float(),trace,kind),-1)
    return u,trace


class Contact(nn.Module):
    def __init__(self,family):
        super().__init__()
        width=WIDTHS[family]
        self.sense=Unit(family,INPUTS,width)
        self.emit=nn.Linear(width,1)
        self.terminal=nn.Parameter(torch.zeros(CHANNELS,65))
        with torch.no_grad():
            self.emit.bias.fill_(-2.)

    def start(self,x):
        return (2.*self.emit(self.sense(x))).sigmoid().squeeze(-1)

    def kernel(self):
        return (24.*self.terminal.sigmoid()).softmax(-1)

    def step(self,available,trace,cues,ready):
        level=self.start(cues)*ready
        send=level*available
        pulse=torch.cat((send[:,None],trace[:,:-1]),1)
        return available-send,pulse

    def output(self,native,pulse,bank):
        taps=(pulse[:,None] @ bank).squeeze(1)
        return native*(1.-taps.sum(-1,keepdim=True)).clamp_min(0.)+taps @ self.kernel()

    def batch(self,evidence,enabled,bank):
        # The whole teacher-forced impulse response as a product of
        # retentions and a sliding window of the start amplitudes.
        rise=self.start(evidence)*enabled
        before=F.pad((1.-rise).cumprod(1)[:,:-1],(1,0),value=1.)
        curr=rise*before
        wave=F.pad(curr,(POSITIONS-1,0)).unfold(1,POSITIONS,1).flip(-1)
        return wave @ bank


class Verbatim(Renew):
    def __init__(self,base,dev,selector,ear,bridge):
        super().__init__(base,dev,selector,ear)
        self.bridge=bridge

    def initial(self,b):
        z=lambda *shape:torch.zeros((b,*shape),device=self.dev)
        return (*super().initial(b),z(SLOTS,POSITIONS,CHANNELS),z().bool(),z().long(),
                z(),z(POSITIONS),z(65))

    def listen(self,state,idx,raw):
        ids=encode(raw,self.dev)
        accept,term,pattern,nxt=self.ear.hear(ids,state[12].index_select(0,idx))
        state[12].index_copy_(0,idx,nxt)
        enable=accept>0
        asserted=enable & term.ne(TERM) & pattern.eq(COPY).any(-1)
        meta=torch.cat((enable.long()[:,None],term[:,None],pattern),1).tolist()
        phrases=[render(a,*z[:2],z[2:]) for a,z in zip(raw,meta,strict=True)]
        incoming=encode(phrases,self.dev)
        code=self.message(state,idx,incoming)
        self.release(state,idx,code,asserted)
        # Only the new sensory word can write this array. Asking a question
        # leaves it alone. No examiner-supplied topic, address or timing.
        old=state[13].view(-1,POSITIONS,CHANNELS)
        j=SLOTS*idx+code
        new=spelling(ids,term)
        old.index_copy_(0,j,torch.where(asserted[:,None,None],new,old.index_select(0,j)))
        state[14].index_copy_(0,idx,enable)
        # The input interface supplies Q, colon, space and newline, A,
        # colon, space. The opportunity to answer starts at that final space.
        state[15].index_copy_(0,idx,incoming.ne(0).sum(1)+7)
        state[16].index_fill_(0,idx,1.)
        state[17].index_fill_(0,idx,0.)
        state[18].index_fill_(0,idx,0.)
        return phrases,code

    def selected_letters(self,state):
        m=state[13].view(-1,POSITIONS,CHANNELS)
        offset=SLOTS*torch.arange(len(m)//SLOTS,device=m.device)
        return m.index_select(0,offset+state[9])

    def step(self,x,state,extras=None):
        logits,new,record=super().step(x,state[:13])
        bank,armed,left,avail,pulse,trace=state[13:]
        stop=x.eq(0) & left.le(0)
        boundary=x.eq(0) & state[11]
        bank=torch.where(boundary[:,None,None,None],0.,bank)
        armed=armed & ~stop & ~boundary
        left=(left-1).clamp_min(0)
        ready=armed & left.eq(0)
        native=logits.softmax(-1)
        drive,trace=signals(x,new[5],native,trace,ready)
        if self.bridge is None:
            output=native
        else:
            avail,pulse=self.bridge.step(avail,pulse,drive,ready)
            pulse=pulse*ready[:,None]
            output=self.bridge.output(native,pulse,self.selected_letters(state))
        return (output,(*new,bank,armed,left,avail,pulse,trace),(*record,drive,ready))


def assemble(tag,dev,bridge,source=None):
    if source is None:
        source=weights(int(tag[-1]))
    return Verbatim(source,dev,router(tag,dev),load(tag,dev),bridge)
