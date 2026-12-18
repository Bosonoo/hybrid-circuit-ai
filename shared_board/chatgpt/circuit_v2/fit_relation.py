"""Single DUET revision. Relearn conditional changes from the original examples.

The same physical tick, drive scale, inhibition, rehearsal contact and
teacher signals are retained. Everything conditional is fitted on the
lines for which a training target is defined.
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


def difference(x,y):
    x,y=x.double(),y.double()
    centre=x.mean(0,keepdim=True)
    average=y.mean(0,keepdim=True)
    coef=solve(x-centre,y-average)
    return coef, (average.T-coef.double()@centre.T).float()


def teach(model,pad,x,examples):
    y=torch.tensor([r[-1] for r in examples]).bool()
    old=previous(model.core.seed)+list(PRACTICE)
    assert not set(old)&set(r[0] for r in examples)
    joined=torch.cat((contacts(x),contacts(replay(model,pad,old))))
    eye=model.retina
    label=y.float()[:,None]
    shift,base=difference(contacts(x),label)
    eye.admit.weight[1:].copy_(shift+base*eye.admit.weight[:1])
    t=torch.linspace(0.,1.,POINTS,dtype=torch.float64)
    z=clock(t[:,None],model.spectrum.double())
    p=torch.tensor(np.stack([school.demos((j,k),t.numpy()) for _,j,k,v in examples if v]))
    flat=p.transpose(0,1).reshape(POINTS,-1)
    teacher=solve(z,flat).reshape(len(p),3,TERMS).transpose(1,2)
    shape,bias=difference(features(x[y])[:,:-1],teacher.flatten(1))
    eye.trace.weight.copy_(torch.cat((shape,bias),1))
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
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Duet and d["config"]["stage"]=="rehearse_duet"
    seed=model.core.seed
    parent=Duet(seed).eval()
    parent.load_state_dict(model.state_dict(),strict=True)
    parent.core.refresh()
    src=ck.source()
    for k in ("duet","duet_school","fit_duet","coat","well","gamut","ink_current","wave_field","tight_wave","fit_wave",
              "fit_draft","wave_school","draft","paper_window","word_world"):
        assert src[k+".py"]==d["sources"][k+".py"],k
    prior=json.loads((ck.locate(a.checkpoint).parent/"ordered.json").read_bytes())
    assert prior["verified"] and prior["sha256"]==fp(a.checkpoint)
    cfg=io.Config(seed=seed,batch=32,ticks=word_world.FRAMES,device="cpu",
                  stage="rehearse_duet",horizon=250)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",ridge=RIDGE,
              solves=3,centred=True,updates=0,points=POINTS,os_input=False,usd=0)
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
        reader,state,page,x,scores=drawscan(parent,pad,rows,origin,before,reader)
        cnt+=scores["exact"]
        ck.log(folder/"read.jsonl",scores)
        data.extend(rows)
        read.append(x)
    assert cnt==len(data)==256
    fit=teach(model,pad,torch.cat(read),data)
    for key,z in parent.state_dict().items():
        if key=="retina.admit.weight":
            assert torch.equal(z[0],model.state_dict()[key][0])
        elif key!="retina.trace.weight":
            assert torch.equal(z,model.state_dict()[key]),key
    assert all(torch.isfinite(t).all() for t in model.parameters())
    _,final,screen,check,repeat=drawscan(model,pad,rows,origin,before)
    assert torch.equal(check,read[-1])
    assert ck.differences(final._asdict(),d["ctx"])==0.
    assert ck.differences(screen._asdict(),d["scene"])==0.
    info.update(state_exact=True,member_exact=True)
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
