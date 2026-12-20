"""One additional writing direction in the existing role matrix, no new slots."""
import math
import numpy as np
import torch
from torch.nn import functional as F

from tableaur_cell import Reader
from tableau_cell import align,blocks,empty,letters,line,lattice,symbols
from parcel_cell import State


def axis(eye):
    probe=next(eye.parameters()).new_tensor([[1.,0.],[.05,.95]])
    v=F.normalize(F.softplus(eye.timing(probe)),dim=1)
    # Select an orthogonal component, independent of names and appearances.
    q=torch.linalg.qr(v.T.double(),mode="reduced").Q
    p=torch.eye(8,dtype=torch.float64)-q@q.T
    n=F.normalize(p[p.diag().argmax()],dim=0).float()
    assert (v@n).abs().max()<2.e-6
    return n


def section(bank,n):
    return (bank.reshape(-1,8,8,96)*n[None,None,:,None]).sum(2)


def shift(bank,n,pattern):
    return bank+(pattern[:,:,None,:]*n[None,None,:,None]).flatten(1,2)


def settle(old,spelling,shape,count):
    # Simultaneous residual update. Time inside one observation, never
    # additional evidence from a fresh look or from the answer.
    gram=spelling@spelling.T
    gain=gram.sum(1).amax().clamp_min(1.)
    acc=old
    for _ in range(count):
        acc=acc+(shape.T-acc@spelling.T)@spelling/gain
    return acc


def interaction(legend,words):
    # All word positions compete on the affinity of their first three letters.
    active=words[...,0]>0
    code=F.one_hot(words[...,:3].long().clamp(0,32),33)[...,1:].float().flatten(-2)/math.sqrt(3.)
    read=torch.bmm(code,legend.transpose(1,2))
    v=read.norm(dim=-1)
    weights=(14.*v).masked_fill(~active,-1e4).softmax(1)
    current=torch.bmm(weights[:,None,:],read).squeeze(1)
    return F.normalize(current,dim=-1,eps=1e-6),weights


def answer(field,s,x,n):
    # Read without changing committed information. Only the context current
    # and the motor activity evolve while answering.
    link=section(s.bank,n)
    event=shift(s.bank,n,-link)
    content,w=interaction(link,x)
    core=field.core
    sensor=core.listener
    adapted=field.contact
    active=x[...,0]>0
    x=x.long()
    v=(sensor.letters(x+sensor.places)*(x>0).unsqueeze(-1)).sum(-2)*.5
    v=v*(1-w[:,:,None])
    pad=F.pad(v,(0,0,1,1))
    feat=F.silu(sensor.local(torch.cat([pad[:,:-2],v,pad[:,2:]],-1)))
    weight=sensor.meter(feat).transpose(1,2)[:,2:].masked_fill(~active[:,None],-1e4).softmax(-1)
    cues=torch.bmm(weight,feat).flatten(1)
    h=s.slow
    value=h.new_zeros((len(h),96))
    for _ in range(4):
        h=core.cell(torch.cat([cues,value],dim=-1),h)
        r=torch.cat([cues,h],-1)
        base=core.address(r)[:,128:192].reshape(-1,8,8).sum(-1)/math.sqrt(8)
        role=F.normalize(F.softplus(base+adapted.offset(r)),dim=1,eps=1e-6)
        query=(content[:,:,None]*role[:,None,:]).flatten(1)
        value=torch.bmm(query[:,None],event).squeeze(1)
    return State(h,s.bank,s.commits),12.*value.reshape(-1,3,32)[:,:,:26]


def impressions(lens,pixels):
    cols=(155,400,645)
    raw=blocks(np.stack([pixels[95:143,x-24:x+24,1] for x in cols]))
    text=np.stack([pixels[158:174,x-12:x+12,1] for x in cols])
    chars=text.reshape(3,16,3,8).transpose(0,2,1,3).reshape(9,16,8)
    indices=align(lens,chars).reshape(3,3)-65
    return torch.from_numpy(raw),torch.from_numpy(indices)


class Legend(Reader):
    def __init__(self,root,form,seed,model,cycles):
        super().__init__(root,form,seed,True,model)
        self.n=axis(self.core.eye)
        self.cycles=cycles

    def link(self,rgb,s):
        # Within the visible label page, admit just one steady exposure.
        samples=rgb[92:180,80:720,1].reshape(22,4,160,4).sum((1,3),dtype=np.uint16)
        fresh=min(3,s.steady+1) if np.array_equal(s.prior,samples) else 1
        s=s._replace(prior=samples,steady=fresh)
        if fresh<3 or np.array_equal(samples,s.seen):
            return s
        raw,indices=impressions(self.w,rgb)
        if indices.min()<0 or indices.max()>=26:
            return s._replace(fault=6)
        light=self.core.eye
        ids=F.one_hot(indices.long(),32).float().flatten(1)/math.sqrt(3.)
        visible=F.normalize(F.softplus(light.key(F.silu(light.field(raw)))[:,:8]),dim=1,eps=1e-6)
        old=section(s.role.bank,self.n)
        cycles=self.cycles if s.role.commits.item()>2 else 4
        u=settle(old[0],ids,visible,cycles)
        bank=shift(s.role.bank,self.n,u[None]-old)
        role=State(s.role.slow,bank,s.role.commits+1.)
        return s._replace(role=role,seen=samples)

    def query(self,rgb,s):
        x=letters(line(self.w,rgb,68))
        loc=lattice(rgb)
        if x is None or loc is None:
            return s._replace(fault=3)
        caps=symbols(self.w,rgb,loc)
        if caps is None:
            return s._replace(fault=4)
        r,y=answer(self.core,s.role,torch.from_numpy(x[None]),self.n)
        expected=y[0].argmax(-1).numpy().astype(np.int16)+65
        pen=s.hand._replace(keys=caps,place=loc,expected=expected,phase=1)
        return s._replace(role=r,hand=pen,prior=empty(),seen=empty(),steady=0)

    @torch.inference_mode()
    def act(self,rgb,s):
        off=np.zeros(3,np.float32)
        if s.fault:
            return off,s
        if np.array_equal(rgb[2,120],[10,117,86]):
            # Reset only the completed spelling proposal and key map on
            # visible acknowledgement. Keep the live memory of the hand.
            if s.hand.phase:
                if s.hand.next_key!=96 or not s.hand.held:
                    return off,s._replace(fault=8)
                pen=self.initial()._replace(memory=s.hand.memory)
                s=s._replace(hand=pen)
            return off,s
        if np.array_equal(rgb[75,155],[146,79,28]):
            if s.hand.phase:
                return off,s._replace(fault=7)
            return off,self.link(rgb,s)
        return super().act(rgb,s)
