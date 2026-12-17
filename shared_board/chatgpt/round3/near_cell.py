"""R3DRIFTR. Restore nearby candidates and test ambiguous visible fragments."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from drift_cell import Monitor,checksum,TAGS,OUT,fingerprint
from look_cell import Options,K
from look_fit import trained as source

CODE="R3DRIFTR"
MODES=("prior","near","partial","separate")


class Local(Monitor):
    def __init__(self,family,mode):
        super().__init__(family)
        assert mode in MODES
        self.mode=mode

    def prepare(self,st,frame,pos):
        if self.mode=="prior":
            return super().prepare(st,frame,pos)
        obs,_=self.periphery(frame,st,"both")
        tone=obs.surface.mean((1,2))[:,None]
        night=tone<.32
        field=obs.surface.flatten(1)
        hand=(self.site[None]-pos[:,None]).square().sum(-1)
        valid=(self.site[None,:,0]<=122)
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

    def inspect(self,obs,frame,pos,centres,scale=16):
        if self.mode!="partial":
            return super().inspect(obs,frame,pos,centres,scale)
        # Intervention. Discard any contradictory sample under the
        # pointer. A compatible fragment may still be the wrong badge.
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
        available=(xy-pos.round().long()[:,None,None]).abs().amax(-1)>1
        match=(((literal-obs.cue[:,None]).abs()<.0625)|~available).all(-1)&available.any(-1)
        return q*match*supported*inside,location


def trained(tag,mode):
    parent=source(tag,"all")
    net=Local(tag[0],mode)
    net.load_state_dict(parent.state_dict(),strict=True)
    assert checksum(parent)==checksum(net)
    return net.requires_grad_(False).eval()
