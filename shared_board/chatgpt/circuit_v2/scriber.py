"""An optical support test using existing key/ink contacts and 31 extra rows.

The operator sign, bezel, and 8 x 16 alignment are supplied conventions.
Keys teach reciprocal visual contacts. Only the existing hand can press.
"""
from collections import namedtuple
import torch
from torch import nn
from torch.nn import functional as F
import contract as io
from page import normal,header
from pane_field import HEIGHT,WIDTH
from scribe import Scribe,Scribed,banner,row,found


Bound=namedtuple("Bound",Scribed._fields+("extra_ink",))


def brightness(raw):
    level=raw[:,:8].sort(1).values[:,3:4]
    return (raw-level).abs()


def support(signal,known,bank):
    difference=(signal[:,None,None]-known[None]).square().sum(-1)
    native=difference.amin(1)
    trial=(signal[:,None]-bank).square().sum(-1)
    distance=torch.minimum(native,trial)
    response=torch.exp(-4000000.*distance)
    scores=response.topk(2,dim=1).values
    valid=(scores[:,:1]>=.99)&(scores[:,1:]<.01)
    established=(native.amin(1,keepdim=True)<=trial.amin(1,keepdim=True))
    drive=response/response.sum(1,keepdim=True).clamp_min(1.e-6)
    return drive,valid,established


class Scriber(Scribe):
    def __init__(self,seed):
        super().__init__(seed)
        self.known_ink=nn.Parameter(torch.zeros(2,95,8),requires_grad=False)
        self.print_extra=nn.Parameter(torch.zeros(31,128),requires_grad=False)
        self.physical_extra=nn.Parameter(torch.zeros(31,io.K*2),requires_grad=False)

    def initial(self,n):
        x=super().initial(n)
        return Bound(*x,x.held.new_zeros(n,31,8))

    def dimensions(self,s):
        d=super().dimensions(s)
        d["state"]["extra_ink"]=31*8
        return d

    def support(self,light,st):
        source=row(light,st.scribe[:,:1])
        if self.rotate:
            source=source.roll(1,0)
        signal=self.compress(brightness(source))
        live=torch.cat((st.recent.reshape(len(source),64,8),st.extra_ink),1)
        return support(signal,self.known_ink,live)

    def currents(self,obs,p,st):
        t=super().currents(obs,p,st)
        light=obs.pixels[:,0]
        visible=found(banner(light),self.source_mark)
        drive,certain,old=self.support(light,st)
        recalled=self.articulate(F.pad(drive[:,:64],(1,0)))+drive[:,64:] @ self.print_extra
        use=visible&certain&~old
        glyph=torch.where(use,recalled,t[:,64:192])
        return torch.cat((t[:,:64],glyph,t[:,192:]),1)

    def extra(self,obs,st,packet):
        # Use exactly the same opportunity for a physical pairing as
        # LocalInk.write. The other 64 effects live in the existing rows.
        mark=packet.local[:,5,0].flatten(1)
        align=F.linear(normal(mark-mark.mean(1,keepdim=True)),self.bezel).square()
        keys=obs.keys[:,:io.K]
        edge=(keys>st.held[:,3:3+io.K]).any(1,keepdim=True)
        allowed=(align>.999)&edge&obs.fresh[:,None]&~header(obs.pixels)[:,None]
        shift=obs.keys[:,io.K:io.K+1]
        x=torch.cat((keys*(1.-shift),keys*shift),1)
        contact=F.linear(x,self.physical_extra)*allowed
        actual=packet.local[:,3:5,0].flatten(1)
        signal=self.compress(brightness(actual))
        return st.extra_ink+contact[:,:,None]*(signal[:,None]-st.extra_ink)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if obs.pixels.shape[-2:]==(HEIGHT,WIDTH):
            obs,lens=self.observe_field(obs,st)
            st=st._replace(lens=lens)
        light=obs.pixels[:,0]
        out,live,packet=super().tick(obs,st,text,valid,cut)
        more=st.extra_ink if cut or self.block_charge else self.extra(obs,st,packet)
        _,confidence,_=self.support(light,st)
        pause=found(banner(light),self.source_mark)&~confidence
        out=out._replace(keys=out.keys*(~pause),modifiers=out.modifiers*(~pause))
        return out,Bound(*live,more),packet
