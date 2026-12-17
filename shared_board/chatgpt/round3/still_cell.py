"""R3STILL. One visual state, one common choice from coarse and sharp signals.

Inputs are a grey frame, a proprioceptive pointer position, and a mask
for whether the sharp samples arrived. No access to the simulator.
"""
from typing import NamedTuple
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit
from gesture_train import checksum,HOME,OUT
from gesture_world import fingerprint

CODE="R3STILL"
ARMS=("event","blink","level","both")
TAGS=tuple(f+"PE"+str(s) for s in (1,2,3) for f in "CG")
S=128
BLOCK=4
P=32
SIZES=(24,16,8,8,8)
assert sum(n*n for n in SIZES)==1024
ENTRY=9
MINIMUM=.8


class View(NamedTuple):
    # Three co-located 32 x 32 planes and a held motor current.
    reference:torch.Tensor
    surface:torch.Tensor
    motion:torch.Tensor
    confidence:torch.Tensor
    aim:torch.Tensor
    filled:torch.Tensor


class Candidates(NamedTuple):
    x:torch.Tensor
    position:torch.Tensor
    exists:torch.Tensor
    centres:torch.Tensor


def grids(n):
    y,x=torch.meshgrid(torch.arange(n),torch.arange(n),indexing="ij")
    return torch.stack((x,y),-1).reshape(-1,2)


class Watch(nn.Module):
    def __init__(self,family):
        super().__init__()
        width=41 if family=="C" else 16
        self.sensor=nn.Sequential(Unit(family,ENTRY,width),nn.Linear(width,1))
        self.register_buffer("site",grids(P)*BLOCK+2)
        for n in set(SIZES):
            self.register_buffer("at"+str(n),grids(n)-n//2)
        assert sum(p.numel() for p in self.parameters())==1313

    def initial(self,b):
        z=torch.zeros(b,P,P)
        return View(z,z.clone(),z.clone(),torch.zeros(b),torch.zeros(b,2),torch.zeros(b,dtype=torch.bool))

    def periphery(self,frame,st,arm):
        level=F.avg_pool2d(frame[:,None],BLOCK,BLOCK)[:,0]
        first=~st.filled[:,None,None]
        light=(level+.02).log()
        before=torch.where(first,light,st.reference)
        # Same log reference, step and saturation as PRetina.
        delta=torch.trunc((light-before)/.15)
        ref=before+.15*delta
        motion=delta.clamp(-4,4)/4.
        # One fast settling surface updated in screen coordinates.
        # A constant input is a fixed point even without new events.
        surface=torch.where(first,level,.2*st.surface+.8*level)
        pad=F.pad(surface[:,None],(2,2,2,2),mode="reflect")[:,0]
        low=torch.minimum(torch.minimum(pad[:,:-4,2:-2],pad[:,4:,2:-2]),
                          torch.minimum(pad[:,2:-2,:-4],pad[:,2:-2,4:]))
        high=torch.maximum(torch.maximum(pad[:,:-4,2:-2],pad[:,4:,2:-2]),
                           torch.maximum(pad[:,2:-2,:-4],pad[:,2:-2,4:]))
        contrast=torch.maximum(surface-high,low-surface).clamp_min(0)
        pulse=motion.abs()
        if arm=="event":
            priority=pulse
        elif arm=="blink":
            priority=torch.where(first,contrast,pulse)
        elif arm=="level":
            priority=contrast
        else:
            assert arm=="both"
            priority=torch.maximum(pulse,contrast)
        return st._replace(reference=ref,surface=surface,motion=motion,
                           filled=torch.ones_like(st.filled)),priority

    def proposals(self,pos,priority):
        # Preserve a sharp patch on the hand. Spend only the other
        # 448 sharp samples on inspected places. No gaze labels.
        square=(self.site[None]-pos[:,None]).square().sum(-1)
        value=priority.flatten(1).masked_fill(square<8**2,0.)
        centres=[pos.round().long()]
        visible=[torch.ones(len(pos),dtype=torch.bool)]
        for n in SIZES[1:]:
            peak,site=value.max(-1)
            p=self.site[site]
            centres.append(p)
            visible.append(peak>0)
            distance=(self.site[None]-p[:,None]).abs().amax(-1)
            value=value.masked_fill(distance<=n//2,0.)
        return torch.stack(centres,1),torch.stack(visible,1)

    def sharp(self,frame,pos,centre,exists,scale,ambient):
        # Evaluate bright and dark extrema in a fixed patch. The pointer
        # footprint is calibrated. Ignore invalid pixels at the border.
        area=getattr(self,"at"+str(scale))
        p=centre[:,:,None]+area
        x,y=p.unbind(-1)
        inside=(x>=0)&(x<S)&(y>=0)&(y<S)
        pointer=pos.round().long()[:,None,None,:]
        legal=inside&((p-pointer).abs().amax(-1)>1)
        index=(x+S*y).clamp(0,S*S-1)
        samples=frame.flatten(1).gather(1,index.flatten(1)).view_as(x)
        excess=samples.masked_fill(~legal,0.).sum(-1)/legal.sum(-1).clamp_min(1)
        lo=samples.masked_fill(~legal,2.).amin(-1)
        hi=samples.masked_fill(~legal,-1.).amax(-1)
        value=torch.stack((lo,hi),-1)
        active=samples[:,:,None].eq(value[...,None])&legal[:,:,None]
        a=active.sum(-1)
        def span(coordinate):
            z=coordinate[:,:,None].expand_as(active)
            start=z.masked_fill(~active,S).amin(-1)
            end=z.masked_fill(~active,-1).amax(-1)
            return (start+end)*.5,(end-start+1).clamp_min(1)
        cx,w=span(x)
        cy,h=span(y)
        sign=torch.tensor([-1.,1.]).expand_as(value)
        tone=ambient[:,None,None].expand_as(value)
        shape=torch.stack((2*value-1,2*tone-1,sign,(w-4)/4,(h-4)/4,
                    a/16.,a/(w*h),value-tone,value-excess[:,:,None]),-1).clamp(-1.,1.)
        return (shape.flatten(1,2),torch.stack((cx,cy),-1).flatten(1,2),
                (exists[:,:,None] & (a>0)).flatten(1))

    def focus(self,frame,pos,centres,exists,ambient):
        info=[self.sharp(frame,pos,centres[:,sl],exists[:,sl],size,ambient)
              for sl,size in ((slice(0,1),24),(slice(1,2),16),(slice(2,5),8))]
        return Candidates(*(torch.cat(v,1) for v in zip(*info,strict=True)),centres)

    def see(self,frame,pos,st,arm,sharp=True):
        after,priority=self.periphery(frame,st,arm)
        centres,valid=self.proposals(pos,priority)
        available=valid if sharp else torch.zeros_like(valid)
        crops=self.focus(frame,pos,centres,available,after.surface.mean((1,2)))
        return after,crops

    def forward(self,frame,pos,st,arm="both",sharp=True):
        after,options=self.see(frame,pos,st,arm,sharp)
        signals=self.sensor(options.x).squeeze(-1).sigmoid()*options.exists
        rating,location=signals.max(-1)
        point=options.position[torch.arange(len(pos)),location]
        seen=rating>=MINIMUM
        aim=torch.where(seen[:,None],point,st.aim)
        strength=torch.where(seen,rating,.98*st.confidence)
        # A confirmed position can carry the hand while its own image
        # changes. Velocity, maximum speed and braking are fixed here.
        error=aim-pos
        length=error.norm(dim=-1)
        move=(strength>=.4)&(length>.45)
        vector=error*torch.minimum(6./length.clamp_min(.01),torch.full_like(length,.35))[:,None]
        future=after._replace(aim=aim,confidence=strength)
        centres=options.centres.masked_fill(~options.exists[:,::2,None],-1024)
        return future,move,vector*move[:,None],seen,centres
