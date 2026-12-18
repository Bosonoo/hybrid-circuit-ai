"""Fit twelve onset conductances from teacher-labelled examples, local CPU."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from contract import Config
from core import VOCAB,S
from fit_mature import parent_check
from isolate_read import MutedRail
from seam import Dock
import thread_memory as t
import thread_world as w
from trainer import now
from visit_full import write,fp


REG=.0001
CHUNK=32


class Sample(MutedRail):
    """Observe layer one in parallel practice with no feedback or target."""
    def layer(self,i,*args,**kwargs):
        y=super().layer(i,*args,**kwargs)
        if i==1:
            self.seen=y[:,S::S]
        return y


class Moment:
    """Sufficient statistics for the event and background populations."""
    def __init__(self,width):
        self.xx=torch.zeros(2,width+1,width+1,dtype=torch.float64)
        self.xy=torch.zeros(2,width+1,2*t.ROWS,dtype=torch.float64)
        self.count=[0,0]
        self.events=torch.zeros(2*t.ROWS,dtype=torch.long)

    def add(self,x,y):
        a=F.pad(x.flatten(0,1).double(),(0,1),value=1.)
        b=y.flatten()
        for k in (0,1):
            select=(b>=0)==bool(k)
            val=a[select]
            if not len(val):
                continue
            self.count[k]+=len(val)
            self.xx[k].addmm_(val.T,val)
            if k:
                label=F.one_hot(b[select],2*t.ROWS)
                self.events+=label.sum(0)
                self.xy[k].addmm_(val.T,label.double())

    def solve(self,normalise=False):
        xx,xy=(sum(a[i]/(2*n) for i,n in enumerate(self.count)) for a in (self.xx,self.xy))
        mx=xx[-1,:-1]
        my=xy[-1]
        a=xx[:-1,:-1]-torch.outer(mx,mx)
        b=xy[:-1]-torch.outer(mx,my)
        penalty=REG*a.trace()/(len(a) if normalise else 1)
        weight=torch.linalg.solve(a+penalty*torch.eye(len(mx),dtype=a.dtype),b)
        return weight.T.float(),(my-mx@weight).float(),float(penalty)


def survey(core,folder,normalise=False):
    assert type(core) is MutedRail
    core.__class__=Sample
    fitted=Moment(t.FEATURES)
    digest=hashlib.sha256()
    endings=set()
    practice=[]
    check=[]
    try:
        for j,(role,size,names,lessons) in enumerate(w.course(),1):
            x,y,z=w.packet(role,size,lessons)
            endings.update(z)
            practice.extend(names)
            state=core.initial(len(names))
            for a in (x,y):
                digest.update(a.numpy().tobytes())
            for packet,result in zip(x.split(CHUNK,1),y.split(CHUNK,1),strict=True):
                prior=state.v4
                eye=prior.new_zeros(*packet.shape,160)
                one=torch.ones_like(packet,dtype=torch.bool)
                state,_,top=core(eye,state,packet,one)
                before=torch.cat((prior[:,None],top[:,:-1]),1)
                assert torch.equal(state.v1,core.seen[:,-1])
                current=t.features(before,top,F.one_hot(packet,VOCAB).float(),core.seen)
                fitted.add(current,result)
                # Keep every positive and every 31st background position
                # for diagnostics of the training set only.
                keep=result>=0
                keep[:,::31]=True
                check.append((current[keep],result[keep]))
            if j%4==0:
                print(j,role,fitted.count,flush=True)
    finally:
        core.__class__=MutedRail
        if hasattr(core,"seen"):
            del core.seen
    assert len(endings)==1 and len(set(practice))==384
    assert all(fitted.events>0) and fitted.count[1]==2304
    weight,bias,penalty=fitted.solve(normalise)
    end=torch.zeros(VOCAB)
    end[list(endings)]=1.
    x=torch.cat([a for a,_ in check])
    y=torch.cat([b for _,b in check])
    maximum,chosen=F.linear(x,weight,bias).max(1)
    decision=torch.where(maximum>=.5,chosen,-1)
    panel=[]
    for k in range(-1,2*t.ROWS):
        mid=y==k
        panel.append(dict(contact=k,n=int(mid.sum()),right=int((decision[mid]==k).sum()),
                 partial=int(((maximum[mid]>.45)&(maximum[mid]<.55)).sum()),
                 minimum=float(maximum[mid].min()),maximum=float(maximum[mid].max())))
    proof=dict(sha256=digest.hexdigest(),practice=practice,penalty=penalty,close=sorted(endings),
               background=fitted.count[0],events=fitted.count[1],training_subset=panel)
    ck.record(folder/"practice.json",proof)
    return {"core.ending":end,"core.onset.weight":weight,"core.onset.bias":bias},proof


def neutral(parent,child):
    zero=torch.zeros(2,1,160)
    raw=parent.initial(2)
    s=child.initial(2)
    assert torch.equal(s.lkey,t.extend(raw.lkey))
    a,x,z=parent(zero,raw)
    b,y,q=child(zero,s)
    assert not b.lkey[:,t.PREVIOUS:].any()
    return ck.differences((a,x,z),(b._replace(lkey=b.lkey[:,:t.PREVIOUS]),y,q))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    began=time.perf_counter()
    parent,d=assembly.load(a.checkpoint,"cpu")
    info=parent_check(a.checkpoint,"dock.json")
    seed=parent.core.seed
    assert type(parent) is Dock and info["seed"]==seed
    assert info["stage"]==d["config"]["stage"]=="rehearse_dock"
    cfg=replace(Config(**d["config"]),stage="rehearse_thread",device="cpu")
    teacher=None
    if a.mean_from:
        base=parent_check(a.mean_from,"thread.json")
        assert base["seed"]==seed and base["source"]==info["sha256"]
        assert not base.get("normalise") and base["ridge"]==REG and base["sites"]==t.SITES
        teacher=json.loads((ck.locate(a.mean_from).parent/"practice.json").read_bytes())
        assert teacher["sha256"]==base["teacher"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=info["sha256"],
        device="cpu",steps=0,solves=1,roles=list(w.ROLES),sampler=w.TRAIN,sites=t.SITES,chunk=CHUNK,
        batch=w.STUDY,ridge=REG,labels="teacher history, onset role and close",usd=0.,os_input=False)
    if teacher is not None:
        meta.update(normalise=True,base=a.mean_from,divisor=t.FEATURES,base_sha=base["sha256"])
    ck.record(folder/"settings.json",dict(**meta,at=now(),config=asdict(cfg),sources=src))
    fit,proof=survey(parent.core,folder,teacher is not None)
    if teacher is not None:
        assert all(proof[k]==teacher[k] for k in ("sha256","practice","events","background","close"))
        assert abs(proof["penalty"]*t.FEATURES-teacher["penalty"])<=1.e-10
    assert not (set(fit)&set(d["model"])) and all(torch.isfinite(z).all() for z in fit.values())
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,
                                      assembly=meta,model=dict(d["model"],**fit)))
    net,u=assembly.load(pt,"cpu")
    assert type(net) is t.Thread and u["assembly"]==meta
    assert all(torch.equal(u["model"][k],z) for k,z in d["model"].items())
    gap=neutral(parent.core,net.core)
    assert gap==0.
    dims=net.dimensions(net.initial(1))
    added=dims["additions"]-info["dimensions"]["additions"]
    assert added==sum(k.numel() for k in fit.values())
    assert dims["state"]["charges"]-info["dimensions"]["state"]["charges"]==t.EXTRA
    ck.record(folder/"thread.json",dict(**meta,verified=True,checkpoint=pt,sha256=fp(pt),
        teacher=proof["sha256"],dimensions=dims,added=added,gap=gap,elapsed=time.perf_counter()-began))
    print(seed,pt,added,t.EXTRA,[(r["right"],r["n"]) for r in proof["training_subset"]],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--mean-from",help="Original onset fit. Normalise the penalty by feature count.")
    p.add_argument("--name",required=True)
    run(p.parse_args())
