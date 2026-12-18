"""Three least-squares problems. Only scanned practice examples provide order.

The hard-coded temporal examples are supervisors. The transition never sees
a demonstration, a symbol string or a list of names and can run by itself.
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
import numpy as np
from coat import Coat
from draft import contacts
from duet import Duet,features,clock,TERMS
import duet_school as school
from fit_draft import drawscan,RIDGE,solve
from fit_hue import previous
from hue_world import PRACTICE
import paper_window as w
from trainer import now
from visit_full import write,fp
from weave import replay
import word_world

POINTS=881


def teach(model,pad,x,examples):
    y=torch.tensor([r[-1] for r in examples]).bool()
    old=previous(model.core.seed)+list(PRACTICE)
    assert not set(old)&set(r[0] for r in examples)
    joined=torch.cat((contacts(x),contacts(replay(model,pad,old))))
    a=torch.zeros(len(joined),2)
    a[:len(x),0]=1.
    a[:len(x),1]=y.float()
    eye=model.retina
    eye.admit.weight.copy_(solve(joined,a))
    t=torch.linspace(0.,1.,POINTS,dtype=torch.float64)
    z=clock(t[:,None],model.spectrum.double())
    p=torch.tensor(np.stack([school.demos((j,k),t.numpy()) for _,j,k,v in examples if v]))
    flat=p.transpose(0,1).reshape(POINTS,-1)
    teacher=solve(z,flat).reshape(len(p),3,TERMS).transpose(1,2)
    eye.trace.weight.copy_(solve(features(x[y]),teacher.flatten(1)))
    actual=z.float()@eye.trace(features(x[y])).reshape(len(p),TERMS,3)
    delta=(actual[:,:,:2]-p[:,:,:2]).norm(dim=2)
    route,act=eye.admission(x)
    detector=eye.admit(joined)
    approved=route*act
    return dict(old=len(old),old_peak=float(detector[len(x):,0].max()),
           family_min=float(detector[:len(x),0].min()),
           stimulus_min=float(detector[:len(x),1][y].min()),
           stimulus_reject=float(detector[:len(x),1][~y].max()),
           grants=int((approved[:,0][y]>.5).sum()),false=int((approved[:,0][~y]>.5).sum()),
           y_count=int(y.sum()),pre_veto=int((detector[:len(x),1]>.7).sum()),
           old_routes=int((detector[len(x):,0]>.6).sum()),
           pressure_error=float(((actual[:,:,2]>0.)!=(p[:,:,2]>0.)).double().mean()),
           distance_mean=float(delta.mean()),distance_max=float(delta.max()),
           added=sum(v.numel() for m in (eye.trace,eye.admit) for v in m.parameters()))


@torch.no_grad()
def run(a):
    t=time.perf_counter()
    school.verify()
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Coat and d["config"]["stage"]=="rehearse_concord"
    seed=parent.core.seed
    model=Duet(seed).eval()
    loaded=model.load_state_dict(parent.state_dict(),strict=False)
    assert not loaded.unexpected_keys
    assert set(loaded.missing_keys)=={"retina.admit.weight","retina.trace.weight"}
    model.core.refresh()
    src=ck.source()
    for k in ("coat","well","gamut","ink_current","wave_field","tight_wave","fit_wave",
              "fit_draft","wave_school","draft","paper_window","word_world"):
        assert src[k+".py"]==d["sources"][k+".py"],k
    prior=json.loads((ck.locate(a.checkpoint).parent/"concord.json").read_bytes())
    assert prior["verified"] and prior["sha256"]==fp(a.checkpoint)
    cfg=io.Config(seed=seed,batch=32,ticks=word_world.FRAMES,device="cpu",
                  stage="rehearse_duet",horizon=250)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",ridge=RIDGE,
              solves=3,updates=0,points=POINTS,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    reader=state=None
    pad=w.Pad("cpu")
    data=[]
    read=[]
    cnt=0
    for j in range(8):
        before=state
        origin=school.SCHOOL+seed+1009*j
        rows=school.practice(seed,j)
        reader,state,page,x,scores=drawscan(model,pad,rows,origin,before,reader)
        cnt+=scores["exact"]
        ck.log(folder/"read.jsonl",scores)
        data.extend(rows)
        read.append(x)
    assert cnt==len(data)==256
    fit=teach(model,pad,torch.cat(read),data)
    for key,z in parent.state_dict().items():
        assert torch.equal(z,model.state_dict()[key]),key
    assert all(torch.isfinite(t).all() for t in model.parameters())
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
    ck.record(folder/"ordered.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=net.dimensions(net.initial(1)),train=fit,n=cnt,per_stream=position,repeat=repeat,seconds=time.perf_counter()-t))
    print(pt,fit,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
