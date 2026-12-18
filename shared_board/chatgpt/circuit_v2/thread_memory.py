"""A learned onset can open one ordered electrical line to the native speaker.

No sentence strings, numbered inputs or testing code. The six training roles
and the shift topology are design choices. One row holds at most seven
characters and their closing symbol. All charges live inside Charge.lkey.
"""
import torch
from torch import nn
from torch.nn import functional as F
from core import WIDTH,VOCAB
from seam import Dock
from isolate_read import MutedRail
from voice import signal


ROWS=6
SITES=8
PREVIOUS=256
CONTACTS=ROWS*SITES*VOCAB
EXTRA=CONTACTS+2*ROWS*SITES
FEATURES=3*WIDTH+VOCAB


def features(before,after,character,first):
    return torch.cat((signal(before,after,character),first),-1)


def extend(key):
    assert key.shape[1]==PREVIOUS
    return F.pad(key,(0,EXTRA))


def partition(key):
    assert key.ndim==2 and key.shape[1]==PREVIOUS+EXTRA
    native,stored,opening=key.split([PREVIOUS,CONTACTS,EXTRA-CONTACTS],1)
    return native,stored.reshape(-1,ROWS,SITES,VOCAB),opening.reshape(-1,2,ROWS,SITES)


def advance(key,amplitude,letter,close,active):
    """Charge a contact from the input. Reconnect a different one to vo.

    Opening[...,0,:,:] means write the current input. Opening[...,1,:,:]
    means the previously recalled point. First write starts on the next
    character. First read takes effect now, to drive the next character.
    """
    n=len(key)
    _,store,opening=partition(key)
    largest,index=amplitude.max(1)
    wet=((largest-.45)*10).clamp(0.,1.)
    winner=F.one_hot(index,2*ROWS).to(wet.dtype).reshape(n,2,ROWS)
    on=wet[:,None,None]*winner
    # Fill one contact, then rotate the write and read apertures. Suppress
    # the previous spelling when the row is opened to a new observation.
    bank=torch.lerp(store,letter[:,None,None,:],opening[:,0,:,:,None])
    bank=bank*(1.-on[:,0,:,None,None])
    finish=(letter @ close).clamp(0.,1.)
    carried=opening[:,:,:,:-1]*((1.-finish)*(1.-wet))[:,None,None,None]
    next_open=torch.cat((on[:,:,:,None],carried),3)
    push=(next_open[:,1,:,:,None]*bank).sum((1,2))
    level=push.sum(1,keepdim=True).clamp(0.,1.)
    drive=push/level.clamp_min(1.e-6)
    extra=torch.cat((bank.flatten(1),next_open.flatten(1)),1)
    extra=torch.where(active[:,None],extra,key[:,PREVIOUS:])
    return extra,drive,level*active[:,None]


class ThreadCore(MutedRail):
    def __init__(self,seed):
        super().__init__(seed)
        self.onset=nn.Linear(FEATURES,2*ROWS)
        self.ending=nn.Parameter(torch.zeros(VOCAB))
        with torch.no_grad():
            self.onset.weight.zero_()
            self.onset.bias.zero_()

    def initial(self,n):
        s=super().initial(n)
        return s._replace(lkey=extend(s.lkey))

    def forward(self,sense,st,text=None,valid=None):
        if text is None:
            # No component of the added panel changes on the motor clock.
            old=st._replace(lkey=st.lkey[:,:PREVIOUS])
            q,out,top=super().forward(sense,old)
            return q._replace(lkey=torch.cat((q.lkey,st.lkey[:,PREVIOUS:]),1)),out,top
        assert text.shape[:2]==valid.shape==sense.shape[:2]
        packets=[]
        top=[]
        for k in range(text.shape[1]):
            raw=text[:,k]
            now=F.one_hot(raw,VOCAB).float() if raw.ndim==1 else raw
            active=valid[:,k]
            old=st._replace(lkey=st.lkey[:,:PREVIOUS])
            q,_,last=super().forward(sense[:,k:k+1],old,text[:,k:k+1],valid[:,k:k+1])
            start=self.onset(features(st.v4,q.v4,now,q.v1))
            extra,current,voltage=advance(st.lkey,start,now,self.ending,active)
            vo=torch.lerp(q.vo,current,voltage)
            st=q._replace(lkey=torch.cat((q.lkey,extra),1),vo=vo)
            packets.append(vo)
            top.append(last)
        return st,torch.stack(packets,1)*self.cfb.beta.float(),torch.cat(top,1)


class Thread(Dock):
    def __init__(self,seed):
        super().__init__(seed)
        assert type(self.core) is MutedRail
        bank=self.core.mix
        self.core=ThreadCore(seed)
        self.core.mix=bank
