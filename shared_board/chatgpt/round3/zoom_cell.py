"""R3ZOOM. Rescale an expectation before comparing it with local light.

The same weights that made a plan, predicted the light and read the
original picture are active. No fitted classifier or second memory.
"""
from functools import lru_cache
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from step_cell import (Steps,features,heights,unit,embed,choose,LOOKS,COAST,OUT,TAGS,
                       numeric,fork,store,load,checksum)
from step_fit import install
from zoom_world import CODE,reduce,dims,fingerprint

SIZES=(11,13,15,17,19)
ARMS=("local","fixed","global","coarse","smooth","exchange","missing")
BYTES=120828+4*841
WIDTH=23


@lru_cache(None)
def geometry():
    # Luminance resampling follows a physical convention. The inverse
    # of a downsample gives the minimum energy solution, losing detail.
    def resize(m,n):
        return F.interpolate(torch.eye(m)[None],size=n,mode="linear",align_corners=False)[0].T
    back=[]
    smooth=[]
    for size in SIZES:
        r=(19-size)//2
        ps=resize(15,size)
        back.append(F.pad(torch.linalg.pinv(ps.double()).float(),(r,r)))
        smooth.append(F.pad(resize(size,15),(r,r)))
    q=torch.arange(WIDTH*WIDTH)
    pos=torch.stack((q%WIDTH,q//WIDTH),-1)-WIDTH//2
    u=torch.arange(19*19)
    sites=u%19+(u//19)*WIDTH
    return torch.stack(back),torch.stack(smooth),pos,sites


def predict(image):
    # Centred on the same integer pixel at every magnification.
    layers=[]
    for r in SIZES:
        m=F.interpolate(image[:,None],(r,r),mode="bilinear",align_corners=False)[:,0]
        layers.append(F.pad(m,((19-r)//2,)*4))
    return torch.stack(layers,1)


def pooled(layers):
    # Origin of the 24-square is 4 pixels left/above the nominal grid
    # anchor. Centre at 11+phase, fitting all 19 pixels in all phases.
    parts=[F.pad(layers,(2+x,3-x,2+y,3-y)) for y in range(4) for x in range(4)]
    return reduce(torch.stack(parts,2)).flatten(3)


def revisit(template,window,kind,prior):
    # L2-normalize each prediction, compare all shifts to the SAME
    # measured 23-square. No advantage from trimming the comparison
    # region down to a small fragment of the screen.
    n=len(window)
    sharp=dims(window).view(n,WIDTH,WIDTH)
    crop=sharp.unfold(1,19,1).unfold(2,19,1).reshape(n,25,361)
    match=unit(template.flatten(2)) @ crop.transpose(-1,-2)
    if kind in ("fixed","coarse","global"):
        mask=prior[:,None]!=torch.arange(len(SIZES))
        match=match.masked_fill(mask[:,:,None],-torch.inf)
    value,j=match.flatten(1).max(1)
    score=value/sharp.flatten(1).norm(dim=-1).clamp_min(1.e-5)
    return j//25,j%5,(j%25)//5,score


def restore(window,scale,dx,dy,kind):
    inverse,soft,_,sites=geometry()
    address=(dx+WIDTH*dy)[:,None]+sites[None]
    rgb=window.gather(1,address[:,:,None].expand(-1,-1,3)).view(-1,19,19,3)
    matrix=(soft if kind=="smooth" else inverse)[scale,None]
    image=matrix @ rgb.permute(0,3,1,2) @ matrix.transpose(-2,-1)
    return image.permute(0,2,3,1).clamp(0.,1.)


class Zoom(Steps):
    def initial(self,n):
        st=super().initial(n)
        return st._replace(tired=torch.zeros(n,841,5))

    def orient(self,st,frame,arm):
        n=len(frame)
        goal=st.intent
        if arm=="exchange":
            goal=goal[torch.arange(n)^1]
        high=(features(self,goal,"pairs") @ self.retina).view(n,15,15).clamp_min(0.)
        view=reduce(dims(frame))
        field=F.pad(view,(1,1,1,1))
        patches=field.unfold(1,6,1).unfold(2,6,1).reshape(n,841,36)
        templates=pooled(predict(high))
        score=unit(patches) @ unit(templates.flatten(1,2)).transpose(1,2)
        if arm=="fixed":
            score[:,:,torch.arange(80)//16!=2]=-2.
        elif arm=="global":
            # A single zoom factor, taken from the strongest coarse
            # coincidence anywhere on this frame.
            scale=score.amax(1).argmax(1)//16
            mask=scale[:,None]!=torch.arange(80)//16
            score=score.masked_fill(mask[:,None,:],-2.)
        strength,j=score.max(-1)
        phase=j%16
        origin=self.points[None]*4+7+torch.stack((phase%4,phase//4),-1)
        bank=torch.stack((strength*0.,strength,*origin.unbind(-1),j//16),-1)
        return st._replace(surface=view,expected=high.flatten(1),intent=goal,best=st.best*0.,
                           aim=st.aim*0.,tired=bank)

    def sample(self,st,frame):
        pick=st.tired[:,:,1].masked_fill(st.tired[:,:,0]>.25,-torch.inf).argmax(-1)
        b=torch.arange(len(frame))
        site=st.tired[b,pick,2:].long()
        xy=site[:,:2]
        delta=geometry()[2]
        x,y=(xy[:,None]+delta[None]).unbind(-1)
        valid=(x>=0)&(y>=0)&(x<128)&(y<128)
        idx=(x+128*y).clamp(0,16383)
        window=frame.reshape(len(frame),-1,3).gather(1,idx[...,None].expand(-1,-1,3))
        return pick,xy,site[:,2],window.masked_fill(~valid[...,None],0.)

    def inspect(self,st,frame,arm):
        pick,xy,prior,window=self.sample(st,frame)
        template=predict(st.expected.view(-1,15,15))
        scale,dx,dy,fit=revisit(template,window,arm,prior)
        rgb=restore(window,scale,dx,dy,arm)
        sensor=embed(self,rgb)
        quality=(unit(sensor)*unit(st.intent)).sum(-1)
        consistent=heights(self,st.intent).eq(heights(self,sensor)).all(-1)
        point=xy.float()+torch.stack((dx-2,dy-2),-1)
        better=quality>st.best[:,0]
        avoid=(self.points[None]-self.points[pick,None]).abs().amax(-1)<=2
        trace=st.tired.clone()
        trace[:,:,0]=torch.maximum(.9*trace[:,:,0],avoid.float())
        best=torch.stack((quality,consistent.float()),1)
        st=st._replace(aim=choose(better,point,st.aim),tired=trace,
                       best=choose(better,best,st.best))
        return st,point,quality,xy,consistent,11+2*scale,11+2*prior,fit
