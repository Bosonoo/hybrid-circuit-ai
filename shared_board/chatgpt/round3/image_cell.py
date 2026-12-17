"""R3ZOOMR. Verify by predicting what an observation will look like.

In the forward condition, distant evidence is never sharpened. A
prediction from the recalled pen is passed through the same hypothetical
optics as an observation. Only weights from the original fit are used.
"""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from zoom_cell import (Zoom,geometry,SIZES,WIDTH,features,heights,unit,embed,choose,LOOKS,
                       COAST,OUT,TAGS,numeric,fork,store,load,checksum,install,BYTES,predict,pooled)
from step_cell import HOME
from image_world import CODE,reduce,dims,fingerprint

ARMS=("forward","inverse","one","any","exchange","missing","allow")
TAIL=.01


def spectrum(image,both):
    linear=predict(image)
    if not both:
        return linear
    other=[]
    for size in SIZES:
        m=F.interpolate(image[:,None],size=(size,size),mode="nearest")[:,0]
        other.append(F.pad(m,((19-size)//2,)*4))
    return torch.cat((linear,torch.stack(other,1)),1)


def compare(window,spec):
    n=len(window)
    sharp=dims(window).reshape(n,WIDTH,WIDTH)
    block=sharp.unfold(1,19,1).unfold(2,19,1).reshape(n,25,361)
    score=unit(spec.flatten(2)) @ block.transpose(1,2)
    strength,choice=score.flatten(1).max(1)
    index=choice//25
    shift=choice%25
    # Energy measured at the same estimated alignment. A neighbour
    # in the unused margin of the 23-square is no evidence either way.
    norm=block[torch.arange(n),shift].norm(dim=-1)
    return index,shift%5,shift//5,strength/norm.clamp_min(1.e-5)


class Mirror(Zoom):
    def orient(self,st,frame,arm):
        if arm=="inverse":
            return super().orient(st,frame,"local")
        n=len(frame)
        goal=st.intent
        if arm=="exchange":
            goal=goal[torch.arange(n)^1]
        light=(features(self,goal,"pairs") @ self.retina).reshape(n,15,15).clamp_min(0.)
        view=reduce(dims(frame))
        field=F.pad(view,(1,1,1,1))
        patches=field.unfold(1,6,1).unfold(2,6,1).reshape(n,841,36)
        images=spectrum(light,arm!="one")
        templates=pooled(images)
        score=unit(patches) @ unit(templates.flatten(1,2)).transpose(1,2)
        strength,j=score.max(-1)
        phase=j%16
        origin=self.points[None]*4+7+torch.stack((phase%4,phase//4),-1)
        field=torch.stack((strength*0.,strength,*origin.unbind(-1),(j//16)%5),-1)
        return st._replace(surface=view,expected=light.flatten(1),intent=goal,best=st.best*0.,
                           aim=st.aim*0.,tired=field)

    def inspect(self,st,frame,arm):
        if arm=="inverse":
            return super().inspect(st,frame,"local")
        pick,xy,prior,window=self.sample(st,frame)
        spec=spectrum(st.expected.view(-1,15,15),arm!="one")
        index,dx,dy,q=compare(window,spec)
        good=q>=self.floors[index]
        if arm in ("allow","any"):
            good=q>0.
        point=xy.float()+torch.stack((dx-2,dy-2),-1)
        better=q>st.best[:,0]
        avoid=(self.points[None]-self.points[pick,None]).abs().amax(-1)<=2
        trace=st.tired.clone()
        trace[:,:,0]=torch.maximum(.9*trace[:,:,0],avoid.float())
        best=torch.stack((q,good.float()),1)
        st=st._replace(aim=choose(better,point,st.aim),tired=trace,
                       best=choose(better,best,st.best))
        return st,point,q,xy,good,11+2*(index%5),11+2*prior,index


def observer(tag):
    net=install(Mirror(tag),tag,"pairs")
    spec=load(OUT/CODE/(tag+"_fit.json"))
    assert spec["parent"]==checksum(net) and spec["quantile"]==TAIL
    floors=torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True)
    assert torch.equal(floors,torch.tensor(spec["floors"]))
    net.register_buffer("floors",floors)
    assert checksum(net)==spec["model"]
    return net
