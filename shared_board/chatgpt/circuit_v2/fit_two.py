"""Supervised binding, paired pressure and relative motion. Offline fit."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.nn import functional as F
import assembly
from assent import support
import checkpoint as ck
import contract as io
from duet import clock
from fit_draft import solve
from house import LENGTH
from paper_window import Pad
from series_order import K
from trainer import now
from two_paint import Arm,COUNTS,Two,bind,capture
import two_school as school
from visit_full import fp,write
from weave import M,replay
from word_clock import Cadence


def trace(net,pad,examples):
    n=len(examples)
    m=max(map(len,examples))
    ids=torch.tensor([pad.encode(s)+[0]*(m-len(s)) for s in examples])
    lengths=torch.tensor(list(map(len,examples)))
    arm=Arm(*(torch.zeros(n,k) for k in COUNTS))
    spelling=torch.zeros(n,M)
    no=torch.zeros(n,1,dtype=torch.bool)
    prev=no
    for j,index in enumerate(ids.unbind(1)):
        signs=net.spelling_signs[index]
        alpha=net.spelling_active[index]>.5
        word=net.recognise(F.normalize(spelling,dim=1))
        arm=bind(arm,spelling,signs[:,:K],word,no,torch.zeros(n,3),prev,
                 (j<lengths)[:,None]&~alpha,net.roles)
        spelling=torch.where(prev,torch.roll(spelling,37,1),1.)*signs
        prev=alpha
    return arm


def calibrate(net,pad,practice):
    words,labels=school.lexicon()
    x=F.normalize(replay(net,pad,words)[:,:M],dim=1)
    net.recognise.weight.copy_(solve(x,labels))
    groups=[labels[:,0],labels[:,4:8].sum(1),labels[:,8:12].sum(1)]
    for k,active in enumerate(groups):
        mean=x[active>.5,:K].mean(0)
        net.roles[k].copy_(F.normalize(mean,dim=0)*K**.5)
    state=trace(net,pad,[p[0] for p in practice])
    basis,sv=support(state.phrase)
    assert len(basis)<=len(net.syntax),sv[:8]
    net.syntax[:len(basis)].copy_(basis)
    active,allow=capture(state,net.syntax)
    rgb=torch.tensor(np.stack([school.colours.SWATCH[[j,k]] for _,_,_,j,k in practice]))/255.
    measured=torch.stack((state.first[:,1:],state.second[:,1:]),1)
    delta=(measured-rgb).norm(dim=-1)
    report=dict(n=len(practice),optical=False,word_targets=len(words),rank=len(basis),
                maximum=float(delta.max()),accurate=int((delta<.10).all(1).sum()),
                active=int(active.sum()),permission=int(allow.sum()),s=sv[:6].tolist())
    return state,report


def actions(net,state,practice):
    # Teach all four quantities in one shared spectrum. There is no
    # shape identity in the observation and no plan table in the model.
    samples=school.house.SPAN*4+1
    t=torch.linspace(0.,1.,samples,dtype=torch.float64)
    wave=clock(t[:,None],net.spectrum.double())
    target=torch.from_numpy(np.stack([school.objective(i,j,t.numpy()) for _,i,j,_,_ in practice]))
    y=target.transpose(0,1).reshape(samples,-1)
    w=solve(wave,y).reshape(len(practice),4,LENGTH).transpose(1,2)
    net.form.weight.copy_(solve(state.features,w.flatten(1)))
    actual=net.form(state.features).reshape(len(practice),LENGTH,4)
    reconstructed=wave.float() @ actual
    error=(reconstructed[:,:,:2]-target[:,:,:2]).norm(dim=2)
    matches=(reconstructed[:,:,2:]>0)==(target[:,:,2:]>0)
    # Practice labels for the first and second well actions and the
    # demonstrated button on ink. Neither the UI nor the guard drives it.
    contacts=target[:,:,2]>0
    hand=(target[:,:,3]>0).float()[contacts]
    palette=torch.tensor([[1.,0.],[0.,0.]]).repeat(len(practice),1)
    x=torch.cat((palette,torch.stack((hand*0.,hand),1)))
    truth=torch.cat((palette[:,0],hand))
    net.finger.weight.copy_(solve(x,truth[:,None]))
    return dict(samples=samples,examples=len(practice),rmse=float(error.square().mean().sqrt()),
         peak=float(error.max()),pressure=float(matches[:,:,0].float().mean()),
         handedness=float(matches[:,:,1].float().mean()),routing=net.finger.weight.tolist(),
         routing_n=len(x),routing_accuracy=float(((net.finger(x)[:,0]>.5)==truth.bool()).float().mean()))


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Cadence
    seed=parent.core.seed
    src=ck.source()
    for m in ("series_order","word_clock","ground","afterimage","analog","assent",
              "alias_memory","chipview","twin","desk","house","weave","word_contact","contract"):
        assert d["sources"][m+".py"]==src[m+".py"],m
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_two")
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",stage=cfg.stage,
              updates=0,solves=5,os_input=False,usd=0,origin=school.TRAIN+seed)
    ck.record(folder/"settings.json",dict(**info,at=now(),config=asdict(cfg),sources=src))
    model=Two(seed).eval()
    missing,extra=model.load_state_dict(parent.state_dict(),strict=False)
    assert set(missing)=={"roles","syntax","recognise.weight","form.weight","finger.weight"} and not extra
    model.core.refresh()
    practice=school.practice(seed)
    state,language=calibrate(model,Pad("cpu"),practice)
    trajectory=actions(model,state,practice)
    stats=dict(language=language,trajectory=trajectory)
    obj=dict(d,config=asdict(cfg),model=model.state_dict(),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,check=assembly.load(pt,"cpu")
    assert type(restored) is Two
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(check[k],obj[k])==0.,k
    for k,v in parent.state_dict().items():
        assert torch.equal(check["model"][k],v),k
    ck.record(folder/"two.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
                 dimensions=restored.dimensions(restored.initial(1)),practice=stats))
    print(pt,language,trajectory,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    fit(cli.parse_args())
