"""R3FINDR. Does any neighbouring pen plan predict this view better?

All 30 variants are temporary comparisons, never other live thoughts.
No substitute sketch, hidden code or target position enters the model.
"""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from find_cell import (Search,OUT,HOME,TAGS,STATE,FITS,COAST,LOOKS,choose,axis,
                       checksum,fingerprint,pair,numeric,fork,store,load)
from find_fit import attach
from find_cell import head,learn,Span,install
from image_cell import compare,spectrum,heights,SIZES,geometry,WIDTH,dims,unit
from nearby_world import CODE

ARMS=("all","fixed","blind","single","old","lax","distant")
OPTICS=("all","old","lax","distant")


def variants(pen,distant):
    i=torch.arange(30)
    change=F.one_hot(i//5,6)*(1+i%5)[:,None]
    if distant:
        # Similar number of comparisons, but change every stroke site.
        choices=1+((i[:,None]//(5**torch.arange(6)))%5)
        change=choices
    plan=(pen[:,None]+change[None])%6
    return torch.cat((pen[:,None],plan),1)


def project(net,plans,index):
    # Reuse the original 181 by 225 projection at each possible
    # neighbouring plan. Do not refit or add an optical filter.
    y=plans[...,:-1]*6+plans[...,1:]
    x=F.pad(F.one_hot(y,36).flatten(2).float(),(0,1),value=1.)
    native=(x @ net.retina).unflatten(-1,(15,15)).clamp_min(0.)
    output=native.new_zeros(len(native),plans.size(1),19,19)
    for j in index.unique().tolist():
        rows=index.eq(j)
        r=SIZES[j%5]
        opt=dict(mode="bilinear",align_corners=False) if j<5 else dict(mode="nearest")
        m=F.interpolate(native[rows],(r,r),**opt)
        output[rows]=F.pad(m,((19-r)//2,)*4)
    return unit(output.flatten(2))


def vote(prediction,observation):
    # For each competitor h measure progress along p-h. At p this is
    # exactly +1 and at h it is -1, barring indistinguishable projections.
    # Take the least favourable comparison. A weak absolute match is
    # still insufficient when all the alternative sketches are remote.
    p=prediction[:,0:1]
    h=prediction[:,1:]
    numerator=((p-h)*observation[:,None]).sum(-1)
    norm=.5*(p-h).square().sum(-1)
    return (numerator/norm.clamp_min(1.e-5)).amin(1)


def transition(st,point,q,signal):
    take=q>st.best[:,0]
    candidate=torch.stack((q,signal),1)
    old=torch.cat((st.aim,st.best[:,:2]),1)
    tail=st.best[:,2:]
    separate=(point-st.aim).abs().amax(1)>7.
    add=separate&(q>tail[:,2])
    tail=choose(add,torch.cat((point,candidate),1),tail)
    tail=choose(take&separate,old,tail)
    tail[:,3]=torch.where(tail[:,2]>0,tail[:,3],-1.)
    best=torch.cat((choose(take,candidate,st.best[:,:2]),tail),1)
    best[:,1]=torch.where(best[:,0]>0,best[:,1],-1.)
    return best


class Relative(Search):
    optics="all"

    def glance(self,st,frame):
        pick,xy,_,window=self.sample(st,frame)
        spec=spectrum(st.expected.view(-1,15,15),True)
        index,dx,dy,q=compare(window,spec)
        point=xy.float()+torch.stack((dx-2,dy-2),1)
        broad=((q-.90)*10.).clamp(-1.,1.)
        if self.optics=="old":
            signal=((q-self.floors[index])*90.).clamp(-1.,1.)
        elif self.optics=="lax":
            signal=broad
        else:
            pos=(dx+WIDTH*dy)[:,None]+geometry()[3]
            observed=unit(dims(window).gather(1,pos))
            imagined=variants(heights(self,st.intent),self.optics=="distant")
            predicted=project(self,imagined,index)
            margin=vote(predicted,observed)
            signal=torch.minimum(broad,margin).clamp(-1.,1.)
        best=transition(st,point,q,signal)
        avoid=(self.points[None]-self.points[pick,None]).abs().amax(-1)<=2
        trace=st.tired.clone()
        trace[:,:,0]=torch.maximum(.9*trace[:,:,0],avoid.float())
        after=st._replace(aim=choose(q>st.best[:,0],point,st.aim),tired=trace,best=best)
        return after,xy,point,q,11+2*(index%5)


def prepare(tag):
    net=install(Relative(tag),tag,"pairs")
    old=load(OUT/"R3ZOOMR"/(tag+"_fit.json"))
    assert checksum(net)==old["parent"]
    net.register_buffer("floors",torch.load(HOME/"R3ZOOMR"/(tag+".pt"),map_location="cpu",weights_only=True))
    assert checksum(net)==old["model"]
    fields,gains,practice=learn(net,int(tag[-1]))
    assert practice==load(OUT/"R3ROLER"/(tag+"_test.json"))["practice"]
    net.lens=Span(net.lens,fields,gains[0],"consume",net.wiring.control)
    net.requires_grad_(False)
    net.decision=head(tag[0])
    return net.eval()


def trained(tag):
    net=prepare(tag)
    attach(net,tag,"all")
    return net
