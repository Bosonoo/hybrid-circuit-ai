"""R3FIND. A competing visual hypothesis in the one live state.

A learned contact decides whether to wait, ask or use either focus.
The fixed comparator is a strong independently evaluated control.
"""
from pathlib import Path
import sys
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from image_cell import (Mirror,TAGS,OUT,COAST,BYTES,LOOKS,install,load,checksum,store,
                        choose,embed,fork,numeric,fingerprint)
from step_cell import HOME
from span_cell import Span,build
from role_cell import learn
from find_world import CODE,REPLIES,axis
from gesture_model import Unit

FITS=("all","single","sham")
ARMS=(*FITS,"fixed","blind","one")
STILL,ASK,TOP,NEXT=range(4)
STATE=BYTES+16


def head(family):
    w=41 if family=="C" else 16
    net=nn.Sequential(Unit(family,8,w),nn.Linear(w,4))
    assert sum(p.numel() for p in net.parameters())==1316
    return net


def pair(st):
    return torch.stack((st.aim,st.best[:,2:4]),1)


def act(x,arm,unit):
    if arm=="fixed":
        # The alternative gets a literal dictionary for the replies.
        go=x[:,0]>=0
        two=x[:,1]>=0
        yes=x[:,4:].any(-1)
        a,b=x[:,2],x[:,3]
        choose_next=((x[:,4]>0)&(a<0))|((x[:,5]>0)&(a>0))|((x[:,6]>0)&(b<0))|((x[:,7]>0)&(b>0))
        choice=torch.where(yes,TOP+choose_next.long(),torch.where(two,ASK,TOP))
        return torch.where(go,choice,STILL)
    if arm=="one":
        return torch.where(x[:,0]>=0,TOP,STILL)
    if arm=="blind":
        x=x.clone()
        x[:,1]=-1.
    return unit(x).argmax(-1)


def evidence(st,reply):
    # Zoom thresholds are calibration only. Zero means the original
    # acceptance floor. Values can lie on either side of zero.
    fit=st.best[:,[1,5]]
    direction=((st.best[:,2:4]-st.aim)/16.).clamp(-1.,1.)
    phrase=(reply[:,None]==torch.arange(4)).float()
    return torch.cat((fit,direction,phrase),-1)


def reply_ids(st):
    a=axis(pair(st))
    return torch.stack((2*a,2*a+1),1)


def steer(pos,point,go):
    delta=point-pos
    length=delta.norm(dim=-1)
    velocity=delta*torch.minimum(6./length.clamp_min(.01),torch.full_like(length,.35))[:,None]
    return velocity*((length>.45)&go)[:,None]


def apply(st,choice):
    aim=choose(choice==NEXT,st.best[:,2:4],st.aim)
    enable=st.permission*choice.ge(TOP)
    return st._replace(aim=aim,permission=enable)


def run(pos,aim,permitted):
    motion=[]
    for _ in range(COAST):
        v=steer(pos,aim,permitted)
        motion.append(v.norm(dim=-1))
        pos=(pos+v).clamp(1.,126.)
    v=torch.stack(motion,1)
    return pos,v.sum(1),v[:,-5:].sum(1)


class Search(Mirror):
    def initial(self,n):
        st=super().initial(n)
        return st._replace(best=torch.zeros(n,6))

    def glance(self,st,frame):
        partial=st._replace(best=st.best[:,:2])
        new,p,q,c,valid,side,_,j=super().inspect(partial,frame,"forward")
        # Store a signed, bounded distance to the floor instead of a bit.
        evidence=((q-self.floors[j])*90.).clamp(-1.,1.)
        take=q>st.best[:,0]
        first=torch.stack((q,evidence),1)
        old=torch.cat((st.aim,st.best[:,:2]),1)
        other=st.best[:,2:]
        separate=(p-st.aim).abs().amax(1)>7.
        add=separate&(q>other[:,2])
        runner=choose(add,torch.cat((p,first),1),other)
        runner=choose(take&separate,old,runner)
        # An unfilled hypothesis cannot qualify as a valid match.
        runner[:,3]=torch.where(runner[:,2]>0,runner[:,3],-1.)
        best=torch.cat((choose(take,first,st.best[:,:2]),runner),1)
        best[:,1]=torch.where(best[:,0]>0,best[:,1],-1.)
        return new._replace(best=best),c,p,q,side

    def search(self,st,frame):
        st=self.orient(st,frame,"forward")
        tape=[]
        for _ in range(LOOKS):
            st,centre,p,score,side=self.glance(st,frame)
            tape.append(torch.cat((centre,p,score[:,None],side[:,None]),1))
        return st,torch.stack(tape,1)

    def decide(self,st,replies,arm="all"):
        result=act(evidence(st,replies),arm,self.decision)
        return torch.where(st.permission>.5,result,STILL)


def prepare(tag):
    net=install(Search(tag),tag,"pairs")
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
