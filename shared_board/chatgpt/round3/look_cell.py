"""A visual cue and a learned value for one inspection in a shared observer.

The calibrated spatial lattice, polarity, exact badge check and hand law
are supplied. Learned parts share one state transition with no history
outside it. The local two-step units reset for every computation.
"""
from pathlib import Path
from typing import NamedTuple
import sys
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_cell import Watch,Unit,grids,TAGS,OUT,HOME,MINIMUM,checksum,fingerprint

CODE="R3LOOK"
K=10
TRAVEL=38
ARMS=("all","single","sham","salient","nearest","random","compare","oracle","cursor","coarse","no_trace")
FITS=("all","single","sham")
ROW=9


class Focus(NamedTuple):
    reference:torch.Tensor
    surface:torch.Tensor
    motion:torch.Tensor
    confidence:torch.Tensor
    aim:torch.Tensor
    filled:torch.Tensor
    cue:torch.Tensor
    fatigue:torch.Tensor


class Options(NamedTuple):
    x:torch.Tensor
    centre:torch.Tensor
    site:torch.Tensor
    eligible:torch.Tensor
    height:torch.Tensor


def choice(field,j):
    return field[torch.arange(len(j)),j]


class Reader(Watch):
    def __init__(self,family):
        super().__init__(family)
        width=41 if family=="C" else 16
        self.gaze=nn.Sequential(Unit(family,ROW,width),nn.Linear(width,1))
        self.register_buffer("print_area",grids(4)+torch.tensor([2,-2]))
        assert sum(p.numel() for p in self.parameters())==2626

    def initial(self,b):
        return Focus(*super().initial(b),torch.zeros(b,16),torch.zeros(b,32*32))

    def show(self,st,sample):
        # Timed sample on a registered 4 x 4 receptor, just once.
        return st._replace(cue=sample.clone())

    def prepare(self,st,frame,pos):
        obs,_=self.periphery(frame,st,"both")
        tone=obs.surface.mean((1,2))[:,None]
        night=tone<.32
        field=obs.surface.flatten(1)
        hand=(self.site[None]-pos[:,None]).square().sum(-1)
        valid=(hand>=12**2)&(self.site[None,:,0]<=122)
        level=torch.where(night,field,1.-field)
        height,site=level.masked_fill(~valid,-2.).topk(K,dim=1)
        centre=self.site[site]
        left=field.gather(1,(site-1).clamp_min(0))
        right=field.gather(1,site+1)
        eligible=obs.fatigue.gather(1,site)<.1
        cue=(st.cue.mean(-1,keepdim=True)-.5)*4.
        # Inputs contain no cue-candidate product, equality or difference.
        # The first two are sign- and gain-sensitive raw local currents.
        scale=torch.where(night,8.,4.)
        badge=(right-torch.where(night,.25,.5))*scale
        delta=(centre-pos[:,None])/128.
        x=torch.stack((cue.expand_as(right),badge,torch.where(night,-1.,1.).expand_as(right),
                       2.*height-1.,2.*left-1.,delta[:,:,0],delta[:,:,1],
                       2.*tone.expand_as(right)-1.,hand.gather(1,site).sqrt()/181.),-1).clamp(-1.,1.)
        return obs,Options(x,centre,site,eligible,height)

    def select(self,options,arm,extra=None):
        x=options.x
        if arm=="salient":
            value=options.height
        elif arm=="nearest":
            value=-x[:,:,8]
        elif arm=="compare":
            # Known calibration used here and for the fine match.
            value=-(x[:,:,0]-x[:,:,1]*x[:,:,2]).abs()
        elif arm=="oracle":
            # The examiner provides the point in this ceiling only.
            value=-(options.centre-.5-extra[:,None]).norm(dim=-1)
        elif arm=="random":
            value=extra
        else:
            value=self.gaze(x).squeeze(-1)
        index=value.masked_fill(~options.eligible,-torch.inf).argmax(-1)
        return index

    def inspect(self,obs,frame,pos,centres,scale=16):
        # The badge lies within the *same* focus already sampled by sharp.
        # The pointer-only control sees a 24 square at the hand.
        tone=obs.surface.mean((1,2))
        features,xy,legal=self.sharp(frame,pos,centres,
              torch.ones(centres.shape[:2],dtype=torch.bool),scale,tone)
        quality=self.sensor(features).squeeze(-1).sigmoid()*legal
        q,j=quality.view(len(pos),-1,2).max(-1)
        location=xy.view(len(pos),-1,2,2).gather(2,j[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
        anchor=centres-.5
        supported=(location-anchor).norm(dim=-1)<1.
        xy=centres[:,:,None]+self.print_area
        x,y=xy.unbind(-1)
        address=y*128+x
        detail=frame.flatten(1).gather(1,address.flatten(1).clamp(0,16383)).view_as(x)
        inside=((x>=0)&(x<128)&(y>=0)&(y<128)).all(-1)
        literal=torch.where(tone[:,None,None]<.32,1.-2.*detail,detail)
        match=(literal-obs.cue[:,None]).abs().amax(-1)<.0625
        return q*match*supported*inside,location

    def drive(self,st,pos):
        delta=st.aim-pos
        length=delta.norm(dim=-1)
        move=(st.confidence>=.4)&(length>.45)
        velocity=delta*torch.minimum(6./length.clamp_min(.01),torch.full_like(length,.35))[:,None]
        return torch.where(move[:,None],velocity,0.)

    def step(self,st,frame,pos,arm,extra=None):
        # After validation the hand follows the held point. One new
        # inspection at most per tick until then. No oracle in live arms.
        obs,options=self.prepare(st,frame,pos)
        pick=self.select(options,arm,extra)
        gaze=choice(options.centre,pick)
        available=choice(options.eligible,pick)&(st.confidence<.4)
        if arm=="cursor":
            gaze=pos.round().long()
        if arm=="coarse":
            confidence=torch.ones(len(pos))
            location=gaze-.5
        else:
            q,xy=self.inspect(obs,frame,pos,gaze[:,None],24 if arm=="cursor" else 16)
            confidence=q[:,0]
            location=xy[:,0]
        yes=(confidence>=MINIMUM)&available
        rejected=.95*st.fatigue
        row=choice(options.site,pick)
        if arm!="no_trace":
            rejected=rejected.scatter(1,row[:,None],available.float()[:,None])
        obs=obs._replace(fatigue=rejected,confidence=torch.where(yes,confidence,.995*st.confidence),
                         aim=torch.where(yes[:,None],location,st.aim))
        return obs,self.drive(obs,pos),gaze,available,yes

    def coast(self,st,pos):
        # The examination shutter closes after K independent views.
        # There is no new information, just a decaying motor current.
        obs=st._replace(confidence=.995*st.confidence,fatigue=.95*st.fatigue)
        return obs,self.drive(obs,pos)
