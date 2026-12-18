"""Two small paired conductance arrays from a visible owner's tool chart.

Only actual pixels, timing, body state and current internal charges enter.
The authority mark, the alignment of the two sample apertures, their
matching rule and the form of spatial competition are supplied conventions.
"""
from collections import namedtuple
import torch
from torch import nn
from torch.nn import functional as F

from backoff import Backoff,Cautious
from desk import currents,stimulus
from pane_field import HEIGHT,WIDTH
from scribe import banner,found
from series_order import K,LIMIT,residual
from two_paint import capture


Loaded=namedtuple("Loaded",Cautious._fields+("examples",))
EDGE=11
LENGTH=EDGE*EDGE
RANK=3


def evidence(image):
    opponent=image[:,0]-image[:,2]
    symbols=torch.stack([opponent[:,y-5:y+6,23:34] for y in (39,91)],1).flatten(2)
    swatches=torch.stack([opponent[:,y-5:y+6,68:93] for y in (39,91)],1)
    profile=swatches.abs().mean(-1)
    return symbols,F.normalize(profile,dim=-1)


def signals(samples,reply):
    # A physical tool can appear above or below its counterpart. Use
    # the illustrated effect, never chart order, to select a memory row.
    response=(reply>.75).float()
    each=(response.sum(-1)==1.).all(1)&(response.sum(1)==1.).all(1)
    charged=F.normalize(samples,dim=2)
    current=torch.bmm(response.transpose(1,2),charged)
    distinct=(current[:,0]*current[:,1]).sum(-1).abs()<.8
    visible=(samples.norm(dim=-1)>.4).all(1)
    return current*(each&distinct&visible)[:,None,None]


def spatial(pixels,key):
    # Per-visitor cross-correlation, keeping joint location. A black or
    # white pointer can hide up to nine samples in a small symbol.
    x=pixels[:,0:1]-pixels[:,2:3]
    n=len(x)
    total=F.avg_pool2d(x.square(),EDGE,1,EDGE//2)*LENGTH
    z=F.conv2d(x.transpose(0,1).contiguous(),key.view(n,1,EDGE,EDGE),padding=5,groups=n)
    scores=z.transpose(0,1).abs()/total.sqrt().clamp_min(.5)
    peaks=(scores>=.83)&(scores>=F.max_pool2d(scores,9,1,4))
    occupied=peaks.sum((2,3),keepdim=True)==1
    return F.max_pool2d((peaks&occupied).float(),5,1,2)[:,0]


class Width(Backoff):
    def __init__(self,seed):
        super().__init__(seed)
        self.cue_chart=nn.Parameter(torch.zeros(1,256),requires_grad=False)
        self.measure_width=nn.Linear(EDGE,2,bias=False)
        self.measure_width.requires_grad_(False)
        nn.init.zeros_(self.measure_width.weight)
        self.tool_words=nn.Parameter(torch.zeros(2,RANK,K),requires_grad=False)

    def initial(self,n):
        st=super().initial(n)
        return Loaded(*st,st.held.new_zeros(n,2,LENGTH))

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["examples"]=2*LENGTH
        return d

    def recognise_tool(self,arm):
        distance=torch.cat([residual(arm.phrase,v) for v in self.tool_words],1)
        suitable=distance<=LIMIT
        return (suitable&(suitable.sum(1,keepdim=True)==1)).float()

    def phrase(self,st,new,obs,p):
        arm=super().phrase(st,new,obs,p)
        picks=self.recognise_tool(arm)
        ok=torch.cat([capture(arm,v)[1] for v in self.tool_words],1)
        trusted=(st.examples.norm(dim=2)>.9).all(1,keepdim=True)
        allow=(picks.bool()&ok).any(1,keepdim=True)&(arm.routing>.5)&trusted
        return arm._replace(permit=torch.maximum(arm.permit,allow.float()))

    def spectral(self,obs,st):
        image=super().spectral(obs,st)
        mix,_,_,tool,_,_,_,_=currents(st)
        picks=self.recognise_tool(st.arm)
        select=(mix>.5)&(tool>.5)&(st.arm.permit>.5)&(picks.sum(1,keepdim=True)>.5)
        profile=(picks[:,:,None]*st.examples).sum(1)
        rgb=obs.pixels
        field=spatial(rgb,profile)
        x=self.strip-obs.cursor[:,0,None].round()
        y=self.strip-obs.cursor[:,1,None].round()
        mask=(x[:,None,:].abs()<=1)&(y[:,:,None].abs()<=1)
        guided=stimulus(rgb,field.masked_fill(mask,0.))
        return torch.where(select[:,:,None,None],guided,image)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if obs.pixels.shape[-2:]==(HEIGHT,WIDTH):
            obs,lens=self.observe_field(obs,st)
            st=st._replace(lens=lens)
        ready=found(banner(obs.pixels[:,0]),self.cue_chart)
        icons,profile=evidence(obs.pixels)
        implied=signals(icons,self.measure_width(profile))
        active=ready&obs.fresh[:,None]
        store=st.examples if cut else torch.where(active[:,:,None],implied,st.examples)
        out,new,packet=super().tick(obs,st,text,valid,cut)
        # Inspection of this marked teaching surface suppresses the hand.
        # The actual application still drives every physical consequence.
        quiet=out._replace(pressure=out.pressure*~ready,
             drives=torch.cat((out.drives[:,:4],out.drives[:,4:]*~ready),1),
             keys=out.keys*~ready,modifiers=out.modifiers*~ready)
        return out if cut else quiet,Loaded(*new,store),packet
