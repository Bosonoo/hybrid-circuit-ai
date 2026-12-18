"""Learn the endpoints as displacement and fit the remaining shape as a residual.

No goal, formula, path, program, extra cell or fitted detector is added to
the policy. All decomposition happens on the practice demonstrations.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
import contract as io
from draft import contacts
from fit_draft import drawscan,solve,RIDGE
from fit_wave import POINTS
import paper_window as w
from trainer import now
from visit_full import write,fp
from wave_field import basis,TERMS,SCALE
import wave_school as school
from well import Well
import word_world


def targets(model):
    t=torch.linspace(0.,1.,POINTS,dtype=torch.float64)
    p=torch.tensor(np.stack([school.sample(j,t.numpy()) for j in range(len(school.NAMES))]))
    phase=basis(t[:,None],model.rates.double())
    start=p[:,:1,:]
    delta=p[:,-1:,:]-start
    target=p-start-delta*t[None,:,None]
    rest=solve(phase[:,1:],target.permute(1,0,2).reshape(len(t),-1))
    coeff=torch.cat((delta.float(),rest.reshape(8,2,TERMS-1).transpose(1,2)),1)
    return phase.float(),coeff,p.float()


def teach(model,x,examples):
    phase,y,p=targets(model)
    positive=torch.tensor([bool(r[-1]) for r in examples])
    idx=torch.tensor([r[1] for r in examples])[positive]
    act=x[positive]
    sizes=torch.tensor([school.WIDTHS[r[2]] for r in examples])[positive]
    target=p[idx]*sizes[:,None,None]
    raw=model.retina.field(x)

    def error():
        drive=model.retina.field(act)
        estimate=phase @ drive[:,7:].reshape(-1,TERMS,2)
        dist=(estimate*(SCALE*drive[:,5])[:,None,None]-target).norm(dim=-1)
        return dict(mean=float(dist.mean()),maximum=float(dist.max()),
                    endpoint=float(dist[:,-1].mean()),worst_end=float(dist[:,-1].max()),
                    end_by_family={k:float(dist[idx==j,-1].max()) for j,k in enumerate(school.NAMES)})

    before=error()
    weights=solve(contacts(act),y[idx].flatten(1))
    model.retina.wave.weight[7:].copy_(weights)
    assert torch.equal(raw[:,:7],model.retina.field(x)[:,:7])
    assert torch.isfinite(weights).all()
    return dict(rows=len(weights),changed=weights.numel(),before=before,after=error(),
                positive=len(idx),contacts=int(weights.shape[1]))


@torch.no_grad()
def run(a):
    t=time.perf_counter()
    school.verify()
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Well
    seed=model.core.seed
    src=ck.source()
    for k in ("well","gamut","ink_current","wave_field","tight_wave","fit_wave",
              "fit_draft","wave_school","draft","paper_window","word_world"):
        assert src[k+".py"]==d["sources"][k+".py"],k
    prior=json.loads((ck.locate(a.checkpoint).parent/"neighbours.json").read_bytes())
    assert prior["verified"] and prior["sha256"]==fp(a.checkpoint)
    cfg=io.Config(seed=seed,batch=32,ticks=word_world.FRAMES,device="cpu",
                  stage="rehearse_curve_end",horizon=250)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",ridge=RIDGE,
              solves=2,updates=0,points=POINTS,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    reader=state=None
    pad=w.Pad("cpu")
    data=[]
    read=[]
    cnt=0
    for j in range(8):
        before=state
        origin=school.FIRST+seed+1009*j
        rows=school.practice(seed,j)
        reader,state,page,x,scores=drawscan(model,pad,rows,origin,before,reader)
        cnt+=scores["exact"]
        ck.log(folder/"read.jsonl",scores)
        data.extend(rows)
        read.append(x)
    assert cnt==len(data)==256
    original={k:v.clone() for k,v in model.state_dict().items()}
    fit=teach(model,torch.cat(read),data)
    for key,z in model.state_dict().items():
        if key=="retina.wave.weight":
            assert torch.equal(z[:7],original[key][:7])
        else:
            assert torch.equal(z,original[key]),key
    _,final,screen,check,repeat=drawscan(model,pad,rows,origin,before)
    assert torch.equal(check,read[-1])
    position=ck.position(cfg,d["step"])
    assert position==8*word_world.FRAMES
    payload=dict(d,model=model.state_dict(),stamp=cfg.stamp(),config=asdict(cfg),optimizer={},scheduler={},
                 ctx=final._asdict(),scene=screen._asdict(),stream_position=position,position_schema=2,
                 random=ck.rng("cpu"),traces=info,sources=src)
    pt=write(folder,"u000250",payload)
    net,saved=assembly.load(pt,"cpu")
    for k in ("ctx","scene","model","random","stream_position"):
        assert ck.differences(payload[k],saved[k])==0.,k
    assert ck.differences(net.state_dict(),model.state_dict())==0.
    ck.record(folder/"constraint.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              train=fit,n=cnt,per_stream=position,repeat=repeat,seconds=time.perf_counter()-t))
    print(pt,fit,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
