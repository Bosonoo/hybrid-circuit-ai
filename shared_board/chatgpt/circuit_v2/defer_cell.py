"""Electrical candidate contacts resolved from a sentence at a real newline.

The new wires have no role tags, text strings, questions or answer labels.
Storage order, the relative rates and the valid newline convention are fixed.
"""
import torch
from torch import nn
from torch.nn import functional as F
from core import VOCAB
from isolate_read import MutedRail
from seam import Dock
import thread_memory as t
import trail_memory as z


ARM=("late","early","sham","always")
BASE=z.CUT+z.FEATURES
CODE_WIDTH=z.FEATURES+z.WIRES
MORE=t.CONTACTS+z.WIRES+3
CLOSE=.2


def memory(k):
    return t.partition(k[:,:z.CUT])[1]


def extra(k):
    assert k.shape[1]==BASE+MORE
    return k[:,BASE:].split([t.CONTACTS,z.WIRES,1,1,1],1)


def trial(key,now,valid,code,onset,ending):
    """A candidate and its eligibility at this tick, before a decision."""
    pending,head,spent,early,seen=extra(key)
    energy=now @ code
    line=now[:,0:1].clamp(0.,1.)
    previous=key[:,z.CUT:BASE]
    # The criterion at the boundary uses the line just completed.
    chain=z.propagate(previous,energy,valid,line[:,0])
    fraction=(1.-spent)*CLOSE
    first=(head+energy*fraction)*(1.-line)
    used=(spent+fraction)*(1.-line)
    aperture=key[:,t.PREVIOUS+t.CONTACTS:z.CUT]
    current=torch.cat((key[:,:t.PREVIOUS],pending,aperture),1)
    update,_,_=t.advance(current,onset(chain),now,ending,valid)
    draft=update[:,:t.CONTACTS]
    opened=update[:,t.CONTACTS:].view(-1,2,t.ROWS,t.SITES)
    begin=opened[:,0,:,0].sum(1,keepdim=True)>.0
    # Recalling an association can only access the committed contacts.
    pull=(opened[:,1,:,:,None]*memory(key)).sum((1,2))
    voltage=pull.sum(1,keepdim=True).clamp(0.,1.)
    drive=pull/voltage.clamp_min(1.e-6)
    before=torch.cat((previous,head),1)
    after=torch.cat((chain,first),1)
    evidence=torch.where(line>.5,before,after)
    return draft,update[:,t.CONTACTS:],chain,first,used,begin,evidence,drive,voltage*valid[:,None]


def resolve(key,valid,line,values,score,mode):
    candidate,openings,trace,head,spent,begin,_,drive,voltage=values
    _,_,_,early,seen=extra(key)
    onset=begin&(seen<.5)
    stored=torch.where(onset,score,early)
    present=torch.maximum(begin.to(seen.dtype),seen)
    if mode=="always":
        chosen=torch.ones_like(present)
    elif mode=="early":
        chosen=(stored>0).to(present.dtype)
    else:
        chosen=(score>0).to(present.dtype)
    original=key[:,t.PREVIOUS:t.PREVIOUS+t.CONTACTS]
    committed=torch.lerp(original,candidate,line*chosen)
    pending=torch.lerp(candidate,committed,line)
    new=torch.cat((committed,openings,trace,pending,head,spent,stored*(1.-line),present*(1.-line)),1)
    return torch.where(valid[:,None],new,key[:,t.PREVIOUS:]),drive,voltage


class DeferredCore(z.TrailCore):
    per_line=True

    def __init__(self,seed,mode):
        super().__init__(seed)
        assert mode in ARM
        self.mode=mode
        self.preference=nn.Linear(CODE_WIDTH,1)
        with torch.no_grad():
            self.preference.bias.zero_()
            self.preference.weight.zero_()

    def initial(self,n):
        s=super().initial(n)
        return s._replace(lkey=F.pad(s.lkey,(0,MORE)))

    def contact(self,key,now,valid):
        values=trial(key,now,valid,self.code,self.onset,self.ending)
        voltage=self.preference(values[6])
        level=now[:,0:1].clamp(0.,1.)
        return resolve(key,valid,level,values,voltage,self.mode)

    def physical(self,sense,old,text,valid,key,now):
        return MutedRail.forward(self,sense,old,text,valid)

    def forward(self,sense,st,text=None,valid=None):
        if text is None:
            return super().forward(sense,st,text,valid)
        assert text.shape[:2]==valid.shape==sense.shape[:2]
        packets=[]
        top=[]
        for k in range(text.shape[1]):
            raw=text[:,k]
            now=F.one_hot(raw,VOCAB).float() if raw.ndim==1 else raw
            old=st._replace(lkey=st.lkey[:,:t.PREVIOUS])
            q,_,last=self.physical(sense[:,k:k+1],old,text[:,k:k+1],valid[:,k:k+1],st.lkey,now)
            extra_key,current,voltage=self.contact(st.lkey,now,valid[:,k])
            vo=torch.lerp(q.vo,current,voltage)
            st=q._replace(lkey=torch.cat((q.lkey,extra_key),1),vo=vo)
            packets.append(vo)
            top.append(last)
        return st,torch.stack(packets,1)*self.cfb.beta.float(),torch.cat(top,1)


class Defer(Dock):
    mode="late"
    core_type=DeferredCore

    def __init__(self,seed):
        super().__init__(seed)
        assert type(self.core) is MutedRail
        bank=self.core.mix
        self.core=self.core_type(seed,self.mode)
        self.core.mix=bank


class Early(Defer):
    mode="early"


class Sham(Defer):
    mode="sham"


class Always(Defer):
    mode="always"


CHOICES={"late":Defer,"early":Early,"sham":Sham,"always":Always}
