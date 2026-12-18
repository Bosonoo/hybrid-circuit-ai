"""Estimate the difference between a moving path and a touchdown location.

No teacher entry, stroke identity or geometry goes into the deployed model.
"""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

import assembly
import checkpoint as ck
from contract import Config
from duet import clock
import fit_arrive as old
from fit_mature import parent_check
from fit_two import trace
from house import LENGTH
from join_union import neutral
from land import Land,adjustment
from paper_window import Pad
from seam import Dock
from trainer import now
import two_school as lesson
from visit_full import fp,write


RIDGE=.01
BANDS={"practice":(old.PRACTICE,2.,6.),"prior":(old.HOLD,2.,4.),"late":(19931099,3.,5.25)}


def sample(net,pad,seed,part):
    base,lo,hi=BANDS[part]
    origin=base+seed
    rng=np.random.default_rng(origin)
    held=part!="practice"
    rows=old.examples(seed,held)
    m=len(rows)
    repeats=128 if held else 32
    count=(m,5,repeats)
    labels=trace(net,pad,[text for text,_,_ in rows])
    f=labels.features
    learned=net.form(f).reshape(m,LENGTH,4)[:,:,:2]
    step=np.array(lesson.TOUCH)[:,0][None,:,None]+rng.uniform(lo,hi,count)
    phase=torch.from_numpy(step/lesson.house.SPAN).float().reshape(-1,1)
    z=clock(phase,net.spectrum)
    nominal=torch.bmm(z.reshape(m,5*repeats,LENGTH),learned).reshape(-1,2)
    teachers=np.stack([lesson.house.refs(lesson.profile(i,j))[:,0] for _,i,j in rows])
    ideal=torch.from_numpy(teachers).float()[:,:,None,:].expand(*count,2).reshape(-1,2)
    radius=rng.uniform(0.,3.,count)
    angle=rng.uniform(-np.pi,np.pi,count)
    diff=torch.from_numpy(radius[:,:,:,None]*np.stack((np.cos(angle),np.sin(angle)),3)).float()
    actual=ideal+diff.reshape(-1,2)
    truth=torch.from_numpy(radius<=1.5).flatten()
    feats=f.repeat_interleave(5*repeats,0)
    meta=dict(part=part,origin=origin,low=lo,high=hi,phrases=m,starts=5,per_start=repeats,cases=len(truth))
    return meta,z,feats,nominal,ideal,actual,truth


def solve(z,features,residual,ridge=RIDGE):
    # Accumulate normal equations in blocks so memory does not scale
    # quadratically in the number of position samples.
    p=z.shape[1]*features.shape[1]
    gram=torch.eye(p,dtype=torch.double)*ridge
    load=torch.zeros(p,residual.shape[1],dtype=torch.double)
    for start in range(0,len(z),1024):
        s=slice(start,start+1024)
        x=(z[s,:,None]*features[s,None,:]).flatten(1).double()
        gram.addmm_(x.T,x)
        load.addmm_(x.T,residual[s].double())
    w=torch.linalg.solve(gram,load)
    assert torch.isfinite(w).all()
    return w.reshape(z.shape[1],features.shape[1],-1).transpose(1,2).flatten(0,1).float()


def evaluate(net,s):
    meta,z,f,nominal,ideal,actual,truth=s
    fitted=adjustment(z,net.entry(f))
    zero=adjustment(z,net.entry(torch.zeros_like(f)))
    assert not zero.any()
    def grade(dx):
        estimate=nominal+dx
        err=(estimate-ideal).norm(dim=1)
        return dict(**old.test(meta,estimate-actual,truth,net.arrival),
                    phase_error_mean=float(err.mean()),phase_error_max=float(err.max()))
    before=grade(0.)
    after=grade(fitted)
    assert grade(zero)==before
    passed=(after["early"]<=2 and after["right"]>before["right"] and after["phase_error_mean"]<=.01)
    return dict(before=before,after=after,zeroed_matches=True,passed=passed)


@torch.no_grad()
def fit(a):
    torch.set_num_threads(1)
    info=parent_check(a.checkpoint,"dock.json")
    base,d=assembly.load(a.checkpoint,"cpu")
    seed=base.core.seed
    assert info["verified"] and seed==info["seed"] and type(base) is Dock
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    cfg=replace(Config(**d["config"]),stage="rehearse_land")
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=info["sha256"],
          steps=0,method="ridge",ridge=RIDGE,bands=BANDS,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    pad=Pad("cpu")
    s=sample(base,pad,seed,"practice")
    weight=solve(s[1],s[2],s[4]-s[3])
    assert weight.shape==(2*LENGTH,8)
    net=Land(seed).eval()
    net.load_state_dict(dict(d["model"],**{"entry.weight":weight}),strict=True)
    net.core.refresh()
    start=net.initial(2)
    obs=neutral(start)
    original=base.tick(obs,base.initial(2))
    gap=ck.differences(net.tick(obs,start),original)
    assert gap==0.
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                             sources=src,assembly=meta))
    after,stored=assembly.load(pt,"cpu")
    assert type(after) is Land and all(torch.equal(v,stored["model"][k]) for k,v in d["model"].items())
    assert torch.equal(weight,stored["model"]["entry.weight"])
    assert ck.differences(after.tick(obs,after.initial(2)),original)==0.
    dims=after.dimensions(after.initial(1))
    assert dims["state"]==info["dimensions"]["state"]
    assert dims["additions"]==info["dimensions"]["additions"]+weight.numel()
    scores={}
    for part in BANDS:
        result=evaluate(after,s if part=="practice" else sample(base,pad,seed,part))
        scores[part]=result
        print(seed,part,[(k,result[k]["right"],result[k]["early"],result[k]["late"],
                   result[k]["phase_error_mean"]) for k in ("before","after")],result["passed"],flush=True)
    brief,x,truth=old.cases(base,pad,seed,True)
    check=old.test(brief,x,truth,base.arrival)
    first=scores["prior"]["before"]
    for k in ("cases","right","early","late","near"):
        assert check[k]==first[k]
    assert first["early"]==(8,7,12)[seed-1] and first["late"]==(20,26,29)[seed-1]
    passed=all(scores[p]["passed"] for p in ("prior","late"))
    ck.record(folder/"land.json",dict(**meta,checkpoint=pt,verified=True,neutral=gap,dimensions=dims,
             sha256=fp(pt),same=len(d["model"]),scores=scores,thresholds=passed,
             added=weight.numel(),norm=float(weight.norm()),max=float(weight.abs().max())))
    print(pt,passed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    fit(p.parse_args())
