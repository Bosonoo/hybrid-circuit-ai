"""R3DRIFT. The same visual state with a local changing reference.

Only the support of the last verified marker and badge has a fine
reference. Neither the correct destination nor the nature or time of
any intervention is available to this observer.
"""
from typing import NamedTuple
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from look_cell import Reader,MINIMUM,choice,grids,TAGS,OUT,checksum,fingerprint

CODE="R3DRIFT"
ARMS=("held","mean","quarter","detail","periodic")


class Moving(NamedTuple):
    reference:torch.Tensor
    surface:torch.Tensor
    motion:torch.Tensor
    confidence:torch.Tensor
    aim:torch.Tensor
    filled:torch.Tensor
    cue:torch.Tensor
    fatigue:torch.Tensor
    stamp:torch.Tensor
    age:torch.Tensor


class Monitor(Reader):
    def initial(self,b):
        return Moving(*super().initial(b),torch.zeros(b,2,2,2),torch.zeros(b))

    def fields(self,point,frame,pos):
        # Read two neighbouring 4-square regions, co-located in screen
        # space. Their 2-square subregion sums use the same original
        # pixels as the periphery but require extra computation.
        anchor=(point-1.5).round().long()
        p=anchor[:,None,None]+grids(4)[None,None]+torch.tensor([[0,0],[4,0]])[None,:,None]
        x,y=p.unbind(-1)
        visible=(x>=0)&(x<128)&(y>=0)&(y<128)&(
               (p-pos[:,None,None].round().long()).abs().amax(-1)>1)
        site=(x+y*128).clamp(0,16383)
        exact=frame.flatten(1).gather(1,site.flatten(1)).view_as(x)
        quarters=exact.reshape(len(pos),2,2,2,2,2).mean((3,5))
        return exact,visible,quarters

    def advance(self,st,frame,pos,arm,sharp=True):
        checking=st.confidence>=.4
        obs,candidates=self.prepare(st,frame,pos)
        # The cost refers to independent native-resolution reads.
        # Missing observations never count as contradictory evidence.
        expired=st.age>=.75
        watch=checking&((arm=="detail")|((arm=="periodic")&expired))&sharp
        lost=torch.zeros_like(checking)
        if arm!="held":
            exact,visible,current=self.fields(st.aim,frame,pos)
            residual=current-st.stamp
            if arm=="mean":
                residual=residual.mean((-1,-2),keepdim=True)
            if arm in ("mean","quarter","periodic"):
                # Opposite changes cancel in mean. Splitting them by
                # quadrant before the sum preserves movement on this scale.
                on=residual.clamp_min(0.).sum((-1,-2))
                off=(-residual).clamp_min(0.).sum((-1,-2))
                lost=(((on+off)>.015625)&visible.all(-1)).any(1)&checking
            if arm in ("detail","periodic"):
                night=obs.surface.mean((1,2))<.32
                ideal=torch.where(night[:,None],(1.-st.cue)*.5,st.cue)
                mark=torch.where(night[:,None],.8,.05).expand_as(ideal)
                mismatch=(exact-torch.stack([mark,ideal],1)).abs()>.0625
                lost=lost|((mismatch&visible).flatten(1).any(-1)&watch)
        # At most one independent fixation. A loss discharges the old
        # aim now and permits a new search beginning next tick.
        acquire=~checking&sharp
        received=torch.zeros_like(checking)
        confidence=.995*st.confidence
        aim=st.aim.clone()
        recent=.95*st.fatigue
        stamp=st.stamp.clone()
        age=(st.age+.25).clamp_max(1.)
        age[watch]=0.
        gaze=torch.full_like(pos,-512.)
        gaze[watch]=st.aim[watch]+.5
        if acquire.any():
            mask=acquire&candidates.eligible.any(-1)
            opt=type(candidates)(*(z[mask] for z in candidates))
            if mask.any():
                k=self.select(opt,"all")
                view=choice(opt.centre,k)
                ev=type(st)(*(z[mask] for z in obs))
                q,xy=self.inspect(ev,frame[mask],pos[mask],view[:,None])
                use=q[:,0]>=MINIMUM
                gaze[mask]=view.float()
                received[mask]=use
                recent[mask,choice(opt.site,k)]=1.
                confidence[received]=q[use,0]
                aim[received]=xy[use,0]
                age[received]=0.
                if received.any():
                    stamp[received]=self.fields(aim[received],frame[received],pos[received])[2]
        confidence[lost]=0.
        recent[lost]=0.
        age[lost]=0.
        st=obs._replace(confidence=confidence,aim=aim,fatigue=recent,stamp=stamp,age=age)
        return st,self.drive(st,pos),gaze,received,lost,watch
