"""Selective re-learning from repeated visible consequences of actual keys."""
from collections import namedtuple
import torch
from torch.nn import functional as F
from checked_card import CheckedCard
import contract as io
from page import header,normal
from width import Loaded


Agreed=namedtuple("Agreed",Loaded._fields+("witness",))
ROWS=95
CHANNELS=8
DISTANCE=2.5e-9


def values(st):
    return torch.cat((st.recent.flatten(1),st.extra_ink.flatten(1)),1).reshape(-1,ROWS,CHANNELS)


def update(stored,witness,observation,event,floor=.5):
    # Each physical key has its own two previous evidence vectors. An
    # unused slot has norm zero. TileContacts has a .1 pedestal per value.
    # .5 in the original incorrectly assumes the earlier unit-norm projection.
    d=(witness-observation[:,None]).square().sum(-1)
    repeat=((d<=DISTANCE)&(witness.square().sum(-1)>floor)).any(1)
    new=torch.where((event&repeat)[:,:,None],observation,stored)
    shift=torch.stack((observation,witness[:,0]),1)
    return new,torch.where(event[:,None,:,None],shift,witness)


def measurement(model,obs,before,p):
    # Same receptors as LocalInk.write and Scriber.extra. A committed row
    # might already agree, so equality of old and new alone is insufficient.
    keys=obs.keys[:,:io.K]
    edge=(keys>before.held[:,3:3+io.K]).any(1,keepdim=True)
    raw=p.local[:,5,0].flatten(1)
    bezel=F.linear(normal(raw-raw.mean(1,keepdim=True)),model.bezel).square()
    valid=(bezel>.999)&obs.fresh[:,None]&edge&~header(obs.pixels)[:,None]
    shift=obs.keys[:,io.K:io.K+1]
    extra=F.linear(torch.cat((keys*(1.-shift),keys*shift),1),model.physical_extra)
    return valid&(torch.cat((model.key_read(obs.keys)[:,1:],extra),1)>.5)


class Quorum(CheckedCard):
    floor=.5

    def initial(self,n):
        base=super().initial(n)
        assert type(base) is Loaded
        return Agreed(*base,base.held.new_zeros(n,2,ROWS,CHANNELS))

    def dimensions(self,state):
        d=super().dimensions(Loaded(*state[:-1]))
        d["state"]["witness"]=2*ROWS*CHANNELS
        return d

    def tick(self,obs,st,text=None,valid=None,cut=False):
        assert obs.pixels.shape[-2:]==(128,128)
        prior=Loaded(*st[:-1])
        y,live,p=super().tick(obs,prior,text,valid,cut)
        pairs=st.witness
        if not (cut or self.block_charge):
            event=measurement(self,obs,prior,p)
            bank,pairs=update(values(prior),pairs,values(live),event,self.floor)
            live=live._replace(recent=bank[:,:64].reshape_as(prior.recent),extra_ink=bank[:,64:])
        return y,Agreed(*live,pairs),p


class Pedestal(Quorum):
    # Halfway between an unused row and the minimum 8 * .1^2 energy.
    floor=.04
