"""R3GUIDER. Predict light from the remembered pen and check the pen again.

The contact that reads the six remembered heights also reads a new
sharp crop. The deterministic comparison does not see a target label.
One projection is active in any deployed version.
"""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from guide_cell import (Guide,unit,embed,choose,numeric,fork,OUT,HOME,TAGS,LOOKS,
                         COAST,FLOOR,checksum,store,load)
from guide_fit import install
from step_world import CODE,dims,reduce,segments,fingerprint

FITS=("pairs","latent","scramble")
ARMS=("pairs","cutoff","locked","latent","scramble","render","exchange","missing")


def heights(net,z):
    return net.wiring.body.plan(z).view(-1,6,6).argmax(-1)


def features(net,z,mode):
    if mode=="latent":
        return F.pad(z,(0,117),value=0.)+F.one_hot(torch.full((len(z),),180),181).float()
    y=heights(net,z)
    pairs=6*y[:,:-1]+y[:,1:]
    return F.pad(F.one_hot(pairs,36).flatten(1).float(),(0,1),value=1.)


def light(plan):
    return segments("cpu")[torch.arange(5),plan[:,:-1],plan[:,1:]].amax(1)


def templates(image):
    # All four horizontal and four vertical phases of a fine prediction
    # inside the coarse lattice. Nothing changes in the hand or labels.
    offsets=[F.pad(image,(x,5-x,y,5-y)) for y in range(4) for x in range(4)]
    return reduce(torch.stack(offsets,1)).flatten(2)


class Steps(Guide):
    def __init__(self,tag):
        super().__init__(tag)
        install(self,tag,"predict")
        self.parent=checksum(self)
        self.register_buffer("retina",torch.zeros(181,225))
        p=torch.arange(19*19)
        self.register_buffer("native",torch.stack([p%19,p//19],1)-2)

    def initial(self,n):
        st=super().initial(n)
        return st._replace(expected=torch.zeros(n,225),tired=torch.zeros(n,841,4),
                           best=torch.zeros(n,2))

    def orient(self,st,frame,arm):
        goal=st.intent
        if arm=="exchange":
            goal=goal[torch.arange(len(goal))^1]
        view=reduce(dims(frame))
        if arm=="render":
            high=light(heights(self,goal))
        else:
            high=(features(self,goal,arm) @ self.retina).reshape(-1,15,15).clamp_min(0.)
        # Only the strongest phase lives past this observation. Compute
        # cost includes a comparison at every coarse site and phase.
        field=F.pad(view,(0,1,0,1))
        patches=field.unfold(1,5,1).unfold(2,5,1).reshape(len(frame),841,25)
        score=unit(patches) @ unit(templates(high)).transpose(-1,-2)
        if arm=="locked":
            score[:,:,1:]=-2.
        strength,phase=score.max(-1)
        origin=self.points[None]*4+torch.stack((phase%4,phase//4),-1)
        bank=torch.cat((torch.zeros_like(strength)[...,None],strength[...,None],origin),-1)
        return st._replace(surface=view,expected=high.flatten(1),intent=goal,best=st.best*0.,
                           aim=st.aim*0.,tired=bank)

    def inspect(self,st,frame,arm):
        pick=st.tired[:,:,1].masked_fill(st.tired[:,:,0]>.25,-torch.inf).argmax(-1)
        b=torch.arange(len(frame))
        xy=st.tired[b,pick,2:].long()
        # Each look acquires 19x19 values. Off-frame readings have
        # zero blue-red contrast. All 25 alignments use this one patch.
        x,y=(xy[:,None]+self.native).unbind(-1)
        valid=(x>=0)&(y>=0)&(x<128)&(y<128)
        idx=(x+128*y).clamp(0,16383)
        window=frame.view(len(frame),-1,3).gather(1,idx[...,None].expand(-1,-1,3))
        window=window.masked_fill(~valid[...,None],0.)
        tiles=dims(window).reshape(-1,19,19).unfold(1,15,1).unfold(2,15,1)
        match=unit(tiles.reshape(len(b),25,225)) @ unit(st.expected)[:,:,None]
        shift=match.squeeze(-1).argmax(-1)
        if arm=="locked":
            shift=torch.full_like(shift,12)
        dx,dy=shift%5,shift//5
        start=dx+19*dy
        sites=start[:,None]+(self.offset%128+19*(self.offset//128))
        pixels=window.gather(1,sites[...,None].expand(-1,-1,3))
        sensor=embed(self,pixels)
        quality=(unit(sensor)*unit(st.intent)).sum(-1)
        own=heights(self,st.intent)
        seen=heights(self,sensor)
        consistent=own.eq(seen).all(-1)
        centre=xy.float()+7.
        point=centre+torch.stack((dx-2,dy-2),-1)
        better=quality>st.best[:,0]
        avoid=(self.points[None]-self.points[pick,None]).abs().amax(-1)<=2
        trace=st.tired.clone()
        trace[:,:,0]=torch.maximum(.9*trace[:,:,0],avoid.float())
        best=torch.stack((quality,consistent.float()),1)
        st=st._replace(aim=choose(better,point,st.aim),tired=trace,
                       best=choose(better,best,st.best))
        return st,point,quality,centre,consistent

    def enable(self,st,arm):
        gate=st.best[:,0]>=FLOOR if arm=="cutoff" else st.best[:,1]>.5
        return (st.permission>.5)&gate

    def move(self,st,pos,arm="pairs"):
        delta=st.aim-pos
        length=delta.norm(dim=-1)
        go=self.enable(st,arm)&(length>.45)
        vector=delta*torch.minimum(6./length.clamp_min(.01),torch.full_like(length,.35))[:,None]
        return vector*go[:,None]
