"""Train a single contact response on perturbed practice reaches."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
from arrive import Arrive,confidence
import checkpoint as ck
from contract import Config
from duet import clock
from fit_mature import parent_check
from fit_steady import estimate,L2
from fit_two import trace
from house import LENGTH
from join_union import neutral
from paper_window import Pad
from related import Related
from trainer import now
import two_school as lesson
from visit_full import fp,write


PRACTICE=18511113
HOLD=18531119


def examples(seed,held):
    if not held:
        return [(s,i,j) for s,i,j,_,_ in lesson.practice(seed)]
    return [(lesson.prompt(lesson.FORM[0],i,j,"blue","red"),i,j) for i,j in lesson.pairs(True)]


def cases(net,pad,seed,held):
    origin=(HOLD if held else PRACTICE)+seed
    r=np.random.default_rng(origin)
    names=examples(seed,held)
    pieces=128 if held else 32
    count=(len(names),5,pieces)
    samples=trace(net,pad,[s for s,_,_ in names])
    learned=net.form(samples.features).reshape(len(names),LENGTH,4)[:,:,:2]
    begins=np.array(lesson.TOUCH)[:,0]
    phase=(begins[None,:,None]+r.uniform(2.,4.,count))/lesson.house.SPAN
    basis=clock(torch.from_numpy(phase).float().reshape(-1,1),net.spectrum)
    output=torch.bmm(basis.reshape(len(names),5*pieces,LENGTH),learned).reshape(*count,2)
    ideal=torch.from_numpy(np.stack([lesson.house.refs(lesson.profile(i,j))[:,0]
                       for _,i,j in names])).float()[:,:,None,:]
    radius=r.uniform(0.,3.,count)
    angle=r.uniform(-np.pi,np.pi,count)
    difference=torch.from_numpy(radius[:,:,:,None]*np.stack((np.cos(angle),np.sin(angle)),3)).float()
    actual=ideal+difference
    desired=torch.from_numpy(radius<=1.5).flatten()
    residual=(output-actual).reshape(-1,2)
    error=(output-ideal).norm(dim=-1)
    return dict(origin=origin,phrases=len(names),starts=5,per_start=pieces,cases=len(desired),
       phase_error_mean=float(error.mean()),phase_error_max=float(error.max())),residual,desired


def test(brief,x,truth,weight):
    p=confidence(x,weight).flatten()
    on=p>=.65
    good=int((on==truth).sum())
    false=int((on&~truth).sum())
    miss=int((~on&truth).sum())
    return dict(**brief,right=good,near=int(truth.sum()),early=false,late=miss,
                passed=good>=.94*len(truth),mse=float((truth.float()-p).square().mean()))


@torch.no_grad()
def build(a):
    info=parent_check(a.checkpoint,"related.json")
    base,d=assembly.load(a.checkpoint,"cpu")
    seed=base.core.seed
    assert info["verified"] and info["seed"]==seed and type(base) is Related
    cfg=replace(Config(**d["config"]),stage="rehearse_arrive")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,
        source=info["sha256"],steps=24,l2=L2,threshold=.65,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    pad=Pad("cpu")
    a0,x,t=cases(base,pad,seed,False)
    weight=estimate(x.double().norm(dim=1,keepdim=True),t.double())
    assert torch.isfinite(weight).all() and weight[1]<0.
    train=test(a0,x,t,weight)
    a1,z,y=cases(base,pad,seed,True)
    held=test(a1,z,y,weight)
    assessment=dict(train=train,held=held,coeff=weight.tolist(),half=float(-weight[0]/weight[1]))
    ck.record(folder/"assessment.json",assessment)
    print("Practice and held",assessment,flush=True)
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is Arrive
    net.load_state_dict(dict(d["model"],arrival=weight),strict=True)
    net.core.refresh()
    start=net.initial(2)
    obs=neutral(start)
    original=base.tick(obs,base.initial(2))
    gap=ck.differences(net.tick(obs,start),original)
    assert gap==0.
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                         sources=src,assembly=dict(**meta,**assessment)))
    after,stored=assembly.load(pt,"cpu")
    assert all(torch.equal(v,stored["model"][k]) for k,v in d["model"].items())
    assert torch.equal(weight,stored["model"]["arrival"])
    assert ck.differences(after.tick(obs,after.initial(2)),original)==0.
    dims=after.dimensions(after.initial(1))
    assert dims["state"]==info["dimensions"]["state"]
    assert dims["additions"]==info["dimensions"]["additions"]+2
    ck.record(folder/"arrive.json",dict(**meta,checkpoint=pt,verified=True,neutral=gap,dimensions=dims,
               sha256=fp(pt),same=len(d["model"]),**assessment))
    print(pt,dims["additions"],sum(dims["state"].values()),train["right"],held["right"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(p.parse_args())
