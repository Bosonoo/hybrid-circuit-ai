"""Fit a continuous curve current from supervised pen demonstrations."""
import argparse
from dataclasses import replace,asdict
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import numpy as np

import assembly
import balance
import checkpoint as ck
import contract as io
from draft import contacts
import draft_school as lines
from fit_affirm import project
from fit_draft import drawscan,solve,RIDGE
import paper_window as w
from refocus import Refocus
from trainer import now
from visit_full import write,fp
from wave_field import Wave,SCALE,SPEED,LAG,HARMONICS,TERMS,basis
import wave_school as school

POINTS=257


def demonstrations(net):
    # Targets derive from continuous motion along each practice drawing.
    # No sampled position or formula from this module remains in the policy.
    t=torch.linspace(0.,1.,POINTS,dtype=torch.float64)
    p=torch.tensor(np.stack([school.sample(j,t.numpy()) for j in range(8)]))
    pulse=basis(t[:,None],net.rates.double())
    target=p.permute(1,0,2).reshape(len(t),-1)
    projection=solve(pulse,target).reshape(8,2,TERMS).transpose(1,2).contiguous()
    lengths=torch.tensor([school.nodes(j)[-1] for j in range(8)])
    return pulse.float(),projection,p.float(),lengths


def fit_field(net,pad,seed,x,rows):
    old=sum((balance.practice(seed,j)[0] for j in range(8)),[])
    old.extend(q for j in range(8) for q,d,k,a in lines.practice(seed,j))
    assert len(old)==1280 and set(old).isdisjoint(q[0] for q in rows)
    stash=project(net,pad,old)
    previous=net.retina.evidence(stash)
    pulse,examples,actual,lengths=demonstrations(net)
    names=torch.tensor([j for _,j,_,_ in rows])
    size=torch.tensor([school.WIDTHS[k] for _,_,k,_ in rows])
    go=torch.tensor([y for _,_,_,y in rows],dtype=torch.bool)
    membership=torch.zeros(len(x)+len(old),1)
    membership[:len(x)]=1.
    roles=torch.zeros(len(x),4)
    roles[:,3]=go
    y=torch.cat((size[:,None]/SCALE,lengths[names,None]/4.,examples[names].flatten(1)),1)
    features=contacts(x)
    bank=torch.cat((features,contacts(stash)))
    weights=torch.cat((solve(bank,membership),solve(features,roles),solve(features[go],y[go])))
    net.retina.wave.weight.copy_(weights)
    after=net.retina.evidence(stash)
    old_active=net.retina.field(stash)[:,0]>.6
    response=net.retina.field(x)
    gain,_,role=net.retina.plan(x)
    curve=response[go,7:].reshape(-1,TERMS,2)
    predicted=(pulse @ curve)*(response[go,5]*SCALE)[:,None,None]
    desired=actual[names[go]]*size[go,None,None]
    gap=(predicted-desired).norm(dim=2)
    return dict(active=int((gain>.5).sum()),grant=int(((gain[:,0]>.5)==go).sum()),
        mandatory=int(go.sum()),refusal=int((gain[~go]<.5).sum()),
        role=int((role[go].argmax(1)==3).sum()),previous=len(stash),
        old_misfire=int(old_active.sum()),old_gap=float((previous-after).abs().max()),
        max_error=float(gap.max()),mean_error=float(gap.mean()),curves=len(examples),points=POINTS,
        shape_error=[float(gap[names[go]==j].max()) for j in range(8)],
        family_min=float(response[:,0].min()),old_max=float(net.retina.field(stash)[:,0].max()))


@torch.no_grad()
def run(a):
    begin=time.perf_counter()
    school.verify()
    src=ck.source()
    old,d=assembly.load(a.checkpoint,"cpu")
    assert type(old) is Refocus and fp(d["traces"]["parent"])==d["traces"]["digest"]
    for key in ("refocus","draft","draft_school","fit_draft","weave","word_world",
                "fit_affirm","affirm","balance","turn","word_contact","contract","paper_window"):
        assert src[key+".py"]==d["sources"][key+".py"],key
    prior=json.loads((ck.locate(a.checkpoint).parent/"school.json").read_text())
    assert prior["verified"] and prior["digest"]==fp(a.checkpoint) and prior["after"]["gap"]<1.e-5
    seed=old.core.seed
    cfg=replace(io.Config(**d["config"]),stage="rehearse_wave")
    model=Wave(seed).eval()
    loaded=model.load_state_dict(old.state_dict(),strict=False)
    assert loaded.missing_keys==["retina.wave.weight"] and not loaded.unexpected_keys
    model.core.refresh()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
        device="cpu",sources=src,at=now(),ridge=RIDGE,harmonics=HARMONICS,speed=SPEED,lag=LAG,
        demonstrations=POINTS,training_pairs=school.pairs(False),updates=0,solves=4,os_input=False,usd=0))
    pad=w.Pad("cpu")
    records=[]
    examples=[]
    observations=[]
    reader=state=None
    for j in range(8):
        before=state
        lesson=school.practice(seed,j)
        origin=school.FIRST+seed+1009*j
        reader,state,page,x,evidence=drawscan(old,pad,lesson,origin,before,reader)
        records.append(evidence)
        observations.append(x)
        examples.extend(lesson)
        ck.log(folder/"scan.jsonl",evidence)
        print(j,evidence["exact"],evidence["gap"],flush=True)
    ck.record(folder/"practice.json",dict(lessons=records))
    info=fit_field(model,pad,seed,torch.cat(observations),examples)
    for k,v in old.state_dict().items():
        assert torch.equal(v,model.state_dict()[k]),k
    _,final,screen,lit,again=drawscan(model,pad,lesson,origin,before)
    assert torch.equal(lit,observations[-1])
    assert ck.position(cfg,d["step"])==8*cfg.ticks==d["stream_position"]
    data=dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=model.state_dict(),optimizer={},scheduler={},
        ctx=final._asdict(),scene=screen._asdict(),sources=src,random=ck.rng("cpu"),
        traces=dict(parent=a.checkpoint,digest=fp(a.checkpoint),updates=0,solves=4,learned=info))
    pt=write(folder,"u000250",data)
    net,item=assembly.load(pt,"cpu")
    assert ck.differences(net.state_dict(),model.state_dict())==0.
    assert ck.differences(item["ctx"],data["ctx"])==0.
    result=dict(seed=seed,checkpoint=pt,digest=fp(pt),step=d["step"],inherited=True,updates=0,verified=True,
        per_stream=d["stream_position"],solves=4,after=again,n=len(examples),exact=sum(z["exact"] for z in records),
        distinct=len(set(z[0] for z in examples)),learned=info,dimensions=net.dimensions(net.initial(1)),
        seconds=time.perf_counter()-begin,usd=0)
    ck.record(folder/"school.json",result)
    print(pt,info,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    run(cli.parse_args())
