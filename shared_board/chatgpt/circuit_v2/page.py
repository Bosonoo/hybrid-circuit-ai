"""V2PAGE. A narrow, aligned page, a moving eye and the V2K1R keyboard.

The 48 positions form a fixed raster scanner. It is a circuit component,
not a learned layout search. The three linear arrays are learned optical
and body connections. No text, geometry, length, answer or task input
is accepted by the visual interface. Legacy explicit text arguments are
retained for rehearsal controls, never passed by the window simulator.
"""
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from focus import Bipolar
import contract as io
from keystroke import TypeEye
from sensor import Retina,held,Packet
from rail_core import RailCore
from core import VOCAB
import strobes
import clocked


CELLS=48


def header(pixels):
    # Fixed owner left edge. Four-by-four pooling of a known part of the
    # 32-square peripheral frame. No new high-resolution samples. The task
    # is explicitly limited to this surface. This is not identity proof.
    q=F.avg_pool2d(pixels[:,:1,:16,16:32],4)[:,0]
    z=q-q.mean((1,2),keepdim=True)
    sign=z[:,0,0]
    tile=(((z[:,::2,::2]+z[:,1::2,1::2])-(z[:,1::2,::2]+z[:,::2,1::2]))/4.)
    return (sign.abs()>.02)&((tile*sign[:,None,None]).amin((1,2))>.0004)


class PageEye(TypeEye):
    def aperture(self,obs,centres):
        neutral=(obs.pixels[:,0]-obs.pixels[:,2]).abs().amax((1,2))<.001
        cells=torch.where(neutral[:,None,None],self.cells,centres[:,2:4])
        gaze=centres[:,1]
        x,y=gaze.unbind(1)
        targets=torch.stack((torch.stack((x,y-4.),1),torch.stack((x,y+4.),1)),1)
        view=torch.where(header(obs.pixels)[:,None,None],targets,cells)
        return Retina.aperture(self,obs,torch.cat((centres[:,:2],view,
                               torch.full_like(centres[:,4:5],4.)),1))


class PaperState(NamedTuple):
    charges: tuple
    retina: tuple
    recent: torch.Tensor
    slow: torch.Tensor
    held: torch.Tensor
    contact: tuple
    scan: torch.Tensor
    speak: torch.Tensor
    spent: torch.Tensor


def current(values):
    # Selection is exact forward, with a soft competitive derivative.
    score=(values*8.).softmax(-1)
    best=(torch.arange(values.shape[-1],device=values.device)==
           values.argmax(-1,keepdim=True)).float()
    return best+(score-score.detach())


def normal(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(.00001)


class Page(Bipolar):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=PageEye()
        mixer=self.core.mix
        self.core=RailCore(seed)
        self.core.mix=mixer
        strobes.isolate(self)
        self.reader=nn.Linear(128,VOCAB+1)
        self.articulate=nn.Linear(VOCAB,128,bias=False)
        self.receptor=nn.Linear(io.K*2,VOCAB,bias=False)
        order=torch.arange(CELLS)
        spatial=torch.stack((4+(order%16)*8,24+(order//16)*16),1).float()
        self.register_buffer("row_pos",spatial,persistent=False)
        self.register_buffer("zero_rail",torch.eye(VOCAB)[0:1],persistent=False)

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["page"]=CELLS+2
        return d

    def initial(self,batch):
        st=super().initial(batch)
        z=st.held.new_zeros
        return PaperState(*st,F.pad(z(batch,1)+1.,(0,CELLS-1)),z(batch,1),z(batch,1))

    def read(self,stimulus):
        return self.reader(normal(stimulus))

    def key_read(self,keys):
        down=keys[:,:io.K]
        shift=keys[:,io.K:io.K+1]
        return self.receptor(torch.cat((down*(1.-shift),down*shift),1))

    def scan_select(self,s,active,st):
        return torch.where(active,st.scan @ self.row_pos,s.gaze)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        # Sample the visual scene once. Retain original hand-centered
        # detail and the paired current from each peripheral peak.
        page=header(obs.pixels)[:,None]
        eye=st.retina._replace(gaze=self.scan_select(st.retina,page,st))
        packet,eye_next=self.retina.sample(obs,eye)
        t=self.currents(obs,packet,st)
        sense=self.retina.project_packet(packet)
        cues=packet.optical[:,32:]
        if cut:
            t=t*0.
            sense=sense*0.
            cues=cues*0.
        f=self.alignment(t)
        supported=(f>.9)&page
        here=supported&obs.fresh[:,None]
        entering=here&(st.spent<.5)&(st.speak<.5)
        energy=self.read(t[:,64:192])
        encoded=current(energy)
        terminator=encoded[:,VOCAB:]>.5
        read=entering&~terminator
        begin=entering&terminator
        speaking=page&((st.speak>.5)|begin)
        reply=current(st.contact.vo*self.core.cfb.beta.float())
        # A physical down edge, not the prediction, is the feedback.
        pressed=((obs.keys[:,:io.K]>st.held[:,3:3+io.K]).any(1,keepdim=True))
        back=self.key_read(obs.keys)
        feedback=pressed&(st.speak>.5)&(back.amax(1,keepdim=True)>0.)
        stop=here&speaking&(reply[:,:1]>.5)&~feedback
        emit=here&speaking&~stop
        inlet=torch.where(feedback,back,torch.where(stop,self.zero_rail,encoded[:,:VOCAB]))
        on=read|feedback|stop
        if text is not None:
            assert valid.shape==text.shape==(len(obs.cursor),1)
            inlet=torch.where(valid,F.one_hot(text[:,0],VOCAB).float(),inlet)
            on=on|valid

        # Same V2N and V2BK tick, with the visual rail as an internal port.
        q=self.fast(st.charges,on)
        sampled=clocked.connect(on,st.contact,clocked.sample(q))
        q=q._replace(**sampled._asdict())
        new,logits,top=self.core(sense[:,None],q,inlet[:,None],on)
        new=self.restore(st.charges,new,on)
        retained=clocked.connect(on,clocked.sample(new),st.contact)
        motor=self.mouse(2.*top[:,0]-1.)
        aim=motor[:,5:].tanh()
        scan=torch.where(page,torch.where(read,F.pad(st.scan[:,:-1],(1,0)),st.scan),
                         F.pad(st.scan[:,:1]*0.+1.,(0,CELLS-1)))
        gaze=(st.retina.gaze+24.*aim).clamp(0.,127.)
        eye_next=eye_next._replace(gaze=torch.where(page,scan @ self.row_pos,gaze))
        out_hand=self.contact(new.v4,cues*(~on)).sigmoid()

        # The charge selected by speech modulates the same visual-to-key
        # contacts used for copying. It cannot produce a key in the host.
        # On a page the focus current is available to keys only while
        # addressing a live answer. It is never an external focus bit.
        power=torch.where(page,emit,torch.ones_like(emit)).float()
        shape=torch.where(page,self.articulate(reply),t[:,64:192])
        optical=torch.cat((t[:,:64]*power,shape,t[:,192:]),1)
        act=self.key_logits(new.v4,optical)
        out=io.Output(motor[:,:5].sigmoid(),aim,out_hand,
                 act[:,:io.K+1].softmax(-1),act[:,io.K+1:].sigmoid(),logits[:,0])
        after=PaperState(new,eye_next,st.recent,st.slow,torch.cat((obs.buttons,obs.keys),1),
                    retained,scan,(speaking&~stop).float(),((st.spent.bool()|stop)&page).float())
        audit=torch.cat((page,here,read,encoded.argmax(1,keepdim=True),begin,
                  emit,reply.argmax(1,keepdim=True),feedback,back.argmax(1,keepdim=True),stop,
                  f,energy.amax(1,keepdim=True)),1)
        return out,after,Packet(packet.local,torch.cat((packet.optical[:,:32],audit),1),packet.body)
