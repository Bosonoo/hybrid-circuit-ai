"""R3GLYPH. An additional 6,144 connections inside the electrical state.

Six anonymous banks. 756 letter contacts, 256 ink contacts, one
occupancy and eleven unused contacts per bank. No role word, ID,
location, label, or sorted list of shapes is stored elsewhere.
"""
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit
from glyph_words import (table,WORDS,CHARS,SILENT,TEACH,ASK,POINT,DRAW,PLACE,letters)

CODE="R3GLYPH"
BANKS=6
WIDTH=1024
SOUND=756
INK=256
OCC=SOUND+INK
CELLS=9
TILE=16
SIDE=48
TAGS=tuple(f+mode+seed for seed in "123" for mode in "UA" for f in "CG")


def tile(image):
    a=image.unfold(-2,TILE,TILE).unfold(-2,TILE,TILE)
    return a.flatten(-2).flatten(-3,-2)


def canvas(patches):
    prefix=patches.shape[:-2]
    a=patches.reshape(*prefix,3,3,TILE,TILE)
    return a.transpose(-2,-3).reshape(*prefix,SIDE,SIDE)


def hard(x):
    return x.argmax(-1,keepdim=True).eq(torch.arange(x.shape[-1],device=x.device)).float()


def cosine(a,b):
    return F.normalize(a,dim=-1,eps=1.e-5) @ F.normalize(b,dim=-1,eps=1.e-5).transpose(-2,-1)


class Response(NamedTuple):
    passive: torch.Tensor
    unknown: torch.Tensor
    sound: torch.Tensor
    point: torch.Tensor
    paint: torch.Tensor
    field: torch.Tensor
    update: torch.Tensor
    mode: torch.Tensor
    salience: torch.Tensor
    row: torch.Tensor
    heard: torch.Tensor
    requested: torch.Tensor
    shape: torch.Tensor


class Contacts(nn.Module):
    def __init__(self,family):
        super().__init__()
        keys=table()
        self.register_buffer("vocabulary",torch.tensor(keys+[2**61]))
        self.register_buffer("power",27**torch.arange(CHARS))
        self.register_buffer("rank",torch.arange(BANKS).float())
        self.register_buffer("pair",torch.ones(WORDS,WORDS,dtype=torch.bool).triu(1))
        w=dict(C=66,G=41)[family]
        self.emb=nn.Embedding(len(keys)+1,24,padding_idx=0)
        self.sense=Unit(family,58,w)
        self.emit=nn.Linear(w,27)
        # Positive, adjustable gains and a resting rival for each modality.
        self.focus=nn.Parameter(torch.tensor([1.4,.3,-.5]))
        self.gain=nn.Parameter(torch.full((3,),2.85))
        self.threshold=nn.Parameter(torch.tensor([1.8,1.8,1.8]))
        with torch.no_grad():
            self.emb.weight.mul_(.23)

    def start(self,n):
        return self.emb.weight.new_zeros(n,BANKS,WIDTH)

    def observe(self,picture,sharp):
        # Two planes. Red pointer and grayscale ink. No occupancy mask
        # from the environment. All nine optical windows see both.
        red,ink=tile(picture).unbind(1)
        signal=torch.stack((red.amax(-1),red.mean(-1),ink.mean(-1)),dim=-1)
        normal=self.focus.tanh()
        p=(6.*(signal*normal).sum(-1)).softmax(1)
        if sharp:
            p=hard(p)
        flash=red.amax((1,2))
        view=(p[:,None] @ ink).squeeze(1)*flash[:,None]
        return ink,view,flash

    def language(self,ids,flash,ink,occupied):
        token=(ids*self.power).sum(-1)
        idx=torch.searchsorted(self.vocabulary,token)
        active=token.ne(0)
        idx=(idx+1)*(token==self.vocabulary[idx])
        z=self.emb(idx)
        x,common=z.chunk(2,-1)
        x=x.tanh()
        span=F.pad(x,(0,0,1,1))
        whole=(common*active[...,None]).sum(1).tanh()
        n=active.sum(1,keepdim=True).clamp_min(1)
        i=torch.arange(WORDS,device=ids.device)[None].expand_as(idx)
        unknown=idx.eq(0)&active
        flags=torch.stack((unknown,(ids!=0).float().mean(-1),i==0,i==n-1,
                   (i/n).clamp_max(1),((n-i-1)/n).clamp(0,1),
                   flash[:,None].expand_as(i),ink.amax((1,2))[:,None].expand_as(i),
                   occupied.amax(1)[:,None].expand_as(i),
                   (unknown.sum(1,keepdim=True)/3.).clamp_max(1.).expand_as(i)),dim=-1).float()
        v=self.sense(torch.cat((span[:,:-2],x,span[:,2:],whole[:,None].expand_as(x),flags),-1))
        data=self.emit(v)
        pool,word,two=data[:,:,:3].unbind(-1)
        masked=lambda a:a.masked_fill(~active,-1.e4)
        p=masked(pool).softmax(-1)
        read=(p[:,:,None]*data[:,:,3:]).sum(1)
        return read[:,:6],read[:,6:].view(-1,2,CELLS),masked(word),masked(two)

    def competition(self,score,rail,sharp):
        energy=self.gain[rail].clamp(1.,5.).exp()
        threshold=self.threshold[rail].sigmoid()
        both=score.topk(2,dim=-1).values
        logits=energy*torch.cat((score,torch.zeros_like(score[...,:1])+threshold),-1)
        if sharp:
            accept=(both[...,1]<threshold)&(both[...,0]>threshold)
            return hard(logits)[...,:-1]*accept[...,None]
        veto=(energy*(threshold-both[...,1])).sigmoid()
        return logits.softmax(-1)[...,:-1]*veto[...,None]

    def forward(self,old,ids,picture,sharp=False):
        letters_bank=old[:,:,:SOUND]
        photos=old[:,:,SOUND:OCC]
        occupied=old[:,:,OCC]
        ink,view,flash=self.observe(picture,sharp)
        logits,layout,one,two=self.language(ids,flash,ink,occupied)
        mode=hard(logits) if sharp else logits.softmax(-1)
        space=hard(layout) if sharp else (2.*layout).softmax(-1)
        order=(two[:,:,None]+two[:,None,:]).masked_fill(~self.pair,-1.e4).flatten(1)
        order=(hard(order) if sharp else order.softmax(1)).reshape(-1,WORDS,WORDS)
        simple=hard(one) if sharp else one.softmax(1)
        read=torch.stack([simple,order.sum(-1),order.sum(-2)],1)
        speech=read @ letters(ids)
        # Image contacts participate both in a question and in the
        # competition to admit a first name or a correction.
        live=(occupied>1.e-5).float()
        seen=cosine(view[:,None],photos).squeeze(1)*live
        looking=self.competition(seen,0,sharp)*flash[:,None]
        fresh=self.threshold[0].sigmoid()-.0001*self.rank
        chosen=hard(torch.where(live.bool(),seen,fresh))
        permit=(live.sum(-1)<BANKS)|(seen.max(-1).values>self.threshold[0].sigmoid())
        admit=mode[:,TEACH]*flash*permit
        payload=F.pad(torch.cat((speech[:,0],view,torch.ones_like(flash[:,None])),1),(0,WIDTH-OCC-1))
        nxt=torch.lerp(old,payload[:,None],(admit[:,None]*chosen)[:,:,None])

        # Reverse direction, one name or an ordered pair of names.
        # Two independent matches may not drive the same location.
        by_name=self.competition(cosine(speech,letters_bank)*live[:,None],1,sharp)
        recalled=by_name @ photos
        heard=by_name @ letters_bank
        first,a,b=by_name.unbind(1)
        paired=(a.sum(1)*b.sum(1)-(a*b).sum(1)).clamp(0.,1.)
        loc=self.competition(cosine(recalled[:,:1],ink).squeeze(1),2,sharp)
        point=mode[:,POINT,None]*loc*first.sum(1,keepdim=True)
        single=mode[:,DRAW]*first.sum(1)
        double=mode[:,PLACE]*paired
        paint=single+double
        # The choice of which cells the two voltages drive is learned
        # from requested ink. The windows have no relation labels.
        one_field=space[:,0,:,None]*recalled[:,0,None]
        two_field=space.transpose(1,2) @ recalled[:,1:]
        field=mode[:,DRAW,None,None]*one_field+double[:,None,None]*two_field
        name=(looking[:,None] @ letters_bank).squeeze(1)
        sound=(admit[:,None]*speech[:,0]+mode[:,ASK,None]*name+
               (mode[:,POINT]*loc.sum(-1)+mode[:,DRAW])[:,None]*heard[:,0]+
               double[:,None]*heard[:,1])
        passive=mode[:,SILENT]
        known=admit+mode[:,ASK]*looking.sum(1)+point.sum(1)+paint
        unknown=(1.-passive-known).clamp(0,1)
        # The training harness sees intermediate action and salience
        # only for the deliberately supervised comparison.
        outcome=Response(passive,unknown,sound,point,paint,field,admit,logits,
                         torch.stack((one,two),1),chosen,by_name,speech,looking)
        return nxt,outcome
