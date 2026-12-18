"""Compare a just-returned physical key with a new retinal observation.

One bounded pending letter, one insertion position, one armed current and
two contacts for requesting and releasing a correction. A disagreement
cannot clock the language circuit. No target phrase or application state
is accessible here. Both exposures use the native page reader.
"""
from collections import namedtuple
import torch
from torch import nn
import torch.nn.functional as F
import contract as io
from core import VOCAB
from mirror_edge import SeenEdge
from page import header
from pane_field import Focus,HEIGHT,WIDTH
from quiet_ink import QuietInk,contrast


Written=namedtuple("Written",Focus._fields+("mirror",))
WIDTH_STATE=4+VOCAB
LEVEL=8.


def caret(device):
    # A visible insertion bar printed in the next blank text cell.
    t=torch.arange(128,device=device).reshape(16,8)
    return ((t%8==1)&(t//8>=1)&(t//8<15)).float()


def region(light,position):
    i=position.clamp(0,47).long()
    corner=128*(72+16*(i//16))+8*(i%16)
    u=torch.arange(128,device=light.device)
    index=corner+(u%8)+128*(u//8)
    return light.flatten(1).gather(1,index)


def bar(z):
    d=(z-caret(z.device).flatten()).square().sum(1,keepdim=True)
    return (-d*.5).exp()


def radiance(patch,gain):
    reference=patch[:,:8].sort(1).values[:,3:4]
    return ((patch-reference).abs()/gain.clamp_min(.025)).clamp_max(1.)


def optical(net,cell,following,gain,letter,fresh):
    a,b=radiance(cell,gain),radiance(following,gain)
    old,new=bar(a),bar(b)
    decoded=net.read(a)
    # A learned physical key association predicts a letter. The same
    # reader measures the letter on the display one tick later.
    agree=(decoded.argmax(1,keepdim=True)==letter.argmax(1,keepdim=True)).float()
    return torch.cat((old,new,agree,fresh.float()),1)


class ReturnContact(nn.Module):
    def __init__(self):
        super().__init__()
        self.event=nn.Linear(4,4)
        self.act=nn.Linear(4,io.K+1,bias=False)

    def forward(self,z):
        return self.event((z-.5)*LEVEL),LEVEL*self.act.weight.T


class Mirror(QuietInk,SeenEdge):
    def __init__(self,seed):
        super().__init__(seed)
        self.confirmation=ReturnContact()

    def initial(self,n):
        x=super().initial(n)
        return Written(*x,x.held.new_zeros(n,WIDTH_STATE))

    def dimensions(self,s):
        m=super().dimensions(s)
        m["state"]["feedback_confirm"]=WIDTH_STATE
        return m

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if obs.pixels.shape[-2:]==(HEIGHT,WIDTH):
            obs,lens=self.observe_field(obs,st)
            st=st._replace(lens=lens)
        light=obs.pixels[:,0]
        page=header(obs.pixels)[:,None]
        fresh=obs.fresh[:,None]
        armed,position,debt,sent,latched=st.mirror.split((1,1,1,1,VOCAB),1)
        pending=latched.amax(1,keepdim=True)>.5
        edge=(obs.keys[:,:io.K]>st.held[:,3:3+io.K]).any(1,keepdim=True)
        key=self.key_read(obs.keys)
        requested=torch.where(pending,latched,key)
        active=(armed>.5)&(st.speak>.5)&page
        busy=debt>.5
        acknowledged=edge&(key.amax(1,keepdim=True)>.5)
        act=active&~busy&(acknowledged|pending)
        meter=optical(self,region(light,position),region(light,position+1.),
                       contrast(light)[:,None],requested,fresh)
        response,fingers=self.confirmation(meter)
        choice=response.argmax(1,keepdim=True)
        # Only a clear reading can release the stored event. The
        # inhibited language input and the actual body input are distinct.
        accept=act&fresh&(choice==0)
        disagree=act&fresh&(choice==1)
        wait=act&(~fresh|(choice==3))
        feed=torch.cat((active.float(),requested*accept),1)
        out,new,packet=super().tick(obs,st._replace(mirror=feed),text,valid,cut)
        here=packet.optical[:,33:34]>.5
        armed_now=((armed>.5)|((st.speak<.5)&here&(meter[:,:1]>.9)))&page
        restore=busy&here&(meter[:,:1]>.9)
        # The learned ordinary-key vector is available only while the
        # body is at rest, after an observed discrepancy. A lost receipt
        # cannot repeat the erase key.
        back=active&busy&~restore&here&(sent<.5)&~obs.keys.bool().any(1,keepdim=True)
        inhibit=active&(busy|pending|(act&~accept))
        idle=torch.zeros_like(out.keys)
        corrective=fingers[1:2].softmax(-1)
        keys=torch.where(inhibit,torch.where(back,corrective,idle),out.keys)
        out=out._replace(keys=keys,modifiers=out.modifiers*(~inhibit))
        clock=accept&here
        mark=torch.cat((armed_now.float(),(position+clock.float()).clamp_max(48.),
               (disagree|(busy&~restore)).float(),(back|((sent>.5)&~restore)).float(),
               requested*wait),1)
        mark=mark*armed_now
        return out,Written(*new,mark),packet
