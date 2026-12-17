"""R3SWITCHR. Local competition plus effects of adding a word.

Fit only on the original public interventions. No new task examples.
All stored weights are derived from practice input currents and the
recorded final physical outcomes, never from operation names.
"""
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from switch_cell import Switched,make as parent,checksum,TAGS,OUT,HOME
from switch_practice import unpack,group
from mep_exam import load,store

CODE="R3SWITCHR"
ARMS=("base","match","change")
MIX=.02


def learn(ctrl,d,example):
    assert d["proof"]==example["practice"]
    asked=d["questions"][0].tokens[:,0].long()
    count,_,feature=ctrl.currents(asked)
    v=len(ctrl.known)-1
    x=feature[:,:4*v]
    y=unpack(example["actions"],example["shape"])
    goal=unpack(example["target"],d["target"].shape)
    assert torch.equal(goal,d["target"]) and (count==d["n"]).all()
    # Average independently observed outcomes on identical regional input.
    rows,index=x.unique(dim=0,return_inverse=True)
    good=y.eq(goal[:,None]).all(-1).float()
    votes=x.new_zeros((len(rows),good.size(1))).index_add_(0,index,good)
    votes=votes/torch.bincount(index).float()[:,None]
    df=rows.gt(0).sum(0)
    weight=(1.+((len(rows)+1)/(df+1.)).log()).sqrt()*df.gt(0)
    electrode=F.normalize(rows*weight,dim=-1)
    # Insertion pairs differ at just one word and in just one relative
    # region. Learn an association between the two sets of outcome
    # currents. Direction and sense of the change come from exposure.
    delta=rows[None]-rows[:,None]
    src,dst=torch.where((delta>=0).all(-1)&(delta[:,:,-v:].sum(-1)==1))
    word=delta[src,dst,-v:].argmax(-1)
    a=F.normalize(votes[src],p=1,dim=-1)
    b=F.normalize(votes[dst],p=1,dim=-1)
    flux=x.new_zeros((v,good.size(1),good.size(1)))
    flux.index_add_(0,word,a[:,:,None]*b[:,None,:])
    eye=torch.eye(good.size(1))
    flux=flux*(1.-eye)
    flux=flux/flux.sum(-1,keepdim=True).clamp_min(1.)
    return dict(gain=weight,projection=electrode,votes=votes,flux=flux),len(src)


class Rival(Switched):
    def __init__(self,arm,src,coefficients):
        super().__init__(arm,src)
        self.slope.copy_(src.slope)
        for k,v in coefficients.items():
            self.register_buffer(k,v)

    def panel(self,x,key):
        gain=getattr(self,"gain"+key)
        pattern=getattr(self,"projection"+key)
        votes=getattr(self,"votes"+key)
        flow=getattr(self,"flux"+key)
        cells=x[...,:gain.numel()]
        excite=F.normalize(cells*gain,dim=-1) @ pattern.T
        pressure=(excite.square()[...,None]*votes).amax(-2)
        if self.arm=="change":
            added=cells[...,-len(flow):].clamp_max(1.)
            transition=(added @ flow.flatten(1)).unflatten(-1,flow.shape[1:])
            transition=transition/transition.sum(-1,keepdim=True).clamp_min(1.)
            leave=pressure*transition.sum(-1)
            enter=(pressure[...,None]*transition).sum(-2)
            pressure=pressure-leave+enter
        return pressure

    def choose(self,x):
        number,edge,features=self.currents(x)
        contrast=torch.cat((self.panel(features,"1"),self.panel(features,"2")),-1)
        score=contrast+MIX*(features @ self.slope)
        a=score[...,:3].argmax(-1)
        b=3+score[...,3:].argmax(-1)
        k=torch.where(number==1,a,torch.where(number==2,b,7))
        return edge,k,score


def make(tag,arm,dev="cpu"):
    net=parent(tag,"all","cpu")
    if arm!="base":
        weights=torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True)
        net.control=Rival(arm,net.control,weights)
        doc=load(OUT/CODE/(tag+"_fit.json"))
        assert checksum(net.control)==doc["model"]
    return net.to(dev).eval().requires_grad_(False)


@torch.no_grad()
def train(tag):
    t0=time.time()
    prior=load(OUT/"R3SWITCH"/(tag+"_fit.json"))
    net=parent(tag,"all","cpu")
    coeff={}
    supports=[]
    for n in (1,2):
        d=group(int(tag[-1]),n,"cpu")
        data,npairs=learn(net.control,d,prior["examples"][n-1])
        supports.append(dict(arity=n,rows=len(data["votes"]),insertions=npairs))
        coeff.update({k+str(n):p for k,p in data.items()})
    added=sum(x.numel() for x in coeff.values())
    fitted=Rival("change",net.control,coeff)
    doc=dict(tag=tag,parent=checksum(net.control),body=checksum(net.body),model=checksum(fitted),
             counts=supports,additional=added,seconds=time.time()-t0)
    folder=HOME/CODE
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(coeff,folder/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),doc)
    print(tag,added,supports,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for tag in TAGS:
        train(tag)
