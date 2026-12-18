"""Refit the same endpoint rows from the suppression parent (factorial arm).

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

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_draft import drawscan,RIDGE
from fit_wave import POINTS
import paper_window as w
from trainer import now
from visit_full import write,fp
import wave_school as school
from coat import Coat
from fit_close import teach
import word_world


@torch.no_grad()
def run(a):
    t=time.perf_counter()
    school.verify()
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Coat
    seed=model.core.seed
    src=ck.source()
    for k in ("coat","well","gamut","ink_current","wave_field","tight_wave","fit_wave",
              "fit_draft","wave_school","draft","paper_window","word_world"):
        assert src[k+".py"]==d["sources"][k+".py"],k
    prior=json.loads((ck.locate(a.checkpoint).parent/"chromatic.json").read_bytes())
    assert prior["verified"] and prior["sha256"]==fp(a.checkpoint)
    cfg=io.Config(seed=seed,batch=32,ticks=word_world.FRAMES,device="cpu",
                  stage="rehearse_concord",horizon=250)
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
    independent=f"v2close{seed}/u000250.pt"
    sister,other=assembly.load(independent,"cpu")
    evidence=json.loads((ck.locate(independent).parent/"constraint.json").read_bytes())
    assert evidence["verified"] and evidence["sha256"]==fp(independent)
    assert other["config"]["stage"]=="rehearse_curve_end" and other["config"]["seed"]==seed
    assert ck.differences(model.state_dict(),sister.state_dict())==0.
    info.update(independent=independent,independent_sha=fp(independent),bit_equal=True)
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
    ck.record(folder/"concord.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              train=fit,n=cnt,per_stream=position,repeat=repeat,seconds=time.perf_counter()-t))
    print(pt,fit,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
