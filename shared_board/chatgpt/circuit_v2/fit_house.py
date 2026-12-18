"""Fit longer displacement and pressure responses on scanned practice houses.

The registered time interval and the pressure and movement demonstrations
supply supervision. There is no task label passed at evaluation time.
"""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import alias_school
from alias_memory import prefix,archive
import assembly
from assent import Assent
import checkpoint as ck
import contract as io
from duet import clock
from fit_content import events
from fit_draft import solve,RIDGE,drawscan
from fit_hue import previous
from house import Gallery,original,LENGTH,ORIGINAL
import house_school as school
import hue_world as hue
from paper_window import Pad
from trainer import now
from visit_full import write,fp
from weave import M,GAIN,replay

SAMPLES=4*school.SPAN+1


def calibrate(model,pad,examples,x):
    seed=model.core.seed
    allowed=torch.tensor([bool(e[2]) for e in examples])
    phrases=[s[0] for s in examples]
    prior=[s for s,t in alias_school.teaching(seed)]
    prior+=previous(seed)+list(hue.PRACTICE)
    prior+=[r[0] for i in range(8) for r in alias_school.ui.shapes.practice(seed,i)]
    assert not set(prior).intersection(phrases)
    rehearsal=torch.cat([prefix(replay(model,pad,prior[j:j+256])) for j in range(0,len(prior),256)])
    q=prefix(x)
    both=torch.cat((q,rehearsal))
    goal=(torch.arange(len(both))<len(x)).float()[:,None]
    cue=model.enrol.cue
    cue.weight[:1].copy_(solve(both,goal))

    # Only words exposed on withheld lessons and never on approvals inhibit.
    # This is the GRANT teaching rule. No dictionary at runtime.
    active=events(model,pad,phrases)
    valid=active.abs().amax(2)>.001
    allowed_positions=allowed[:,None]&valid
    source,idx=torch.unique(active[valid],dim=0,return_inverse=True)
    counts=torch.zeros(len(source)).scatter_add_(0,idx,allowed_positions[valid].float())
    word=source[:,:-1]/(GAIN*(M-1)**.5)
    inhibition=solve(word,(counts==0.).float()[:,None])
    cue.weight[1:].copy_(cue.weight[:1]-inhibition)
    outputs=cue(both)
    okay=outputs[:len(q),1]>.80
    return dict(n=len(q),yes=int(allowed.sum()),granted=int((okay&allowed).sum()),
                false=int((okay&~allowed).sum()),family=int((outputs[:len(q),0]>.8).sum()),
                prior=len(prior),recruited=int((outputs[len(q):,0]>.8).sum()),
                firing=float(outputs[:len(q),0].min()),outside=float(outputs[len(q):,0].max()),
                inhibit=int((counts==0).sum()),admit=float(outputs[:len(q),1][allowed].min()),
                refuse=float(outputs[:len(q),1][~allowed].max()))


def trajectories(model,examples,x):
    enabled=torch.tensor([bool(r[-1]) for r in examples])
    # Fit each demonstrated displacement and the two pressure levels, then
    # fit a shared current from the prefix. Repeated terms have no weight
    # table indexed by a house, word or example id.
    u=torch.linspace(0.,1.,SAMPLES,dtype=torch.float64)
    a=clock(u[:,None],model.spectrum.double())
    y=torch.tensor(np.stack([school.teacher(v,u.numpy()) for _,v,k in examples if k]))
    flat=y.transpose(0,1).reshape(SAMPLES,-1)
    target=solve(a,flat).reshape(len(y),3,LENGTH).transpose(1,2)
    keys=prefix(x[enabled])
    model.biaspoint.copy_(keys.mean(0))
    f=keys-model.biaspoint
    mean=target.mean(0,keepdim=True)
    term=solve(f,(target-mean).flatten(1))
    weight=model.retina.trace.weight
    weight[:,ORIGINAL:-1].copy_(term)
    weight[:,-1].copy_(mean.flatten())
    model.interval[1]=school.SPAN*.02
    measured=torch.cat((f,torch.ones_like(f[:,:1])),1) @ weight[:,ORIGINAL:].T
    prediction=a.float() @ measured.reshape(-1,LENGTH,3)
    gap=(prediction[:,:,:2]-y[:,:,:2]).norm(dim=2)
    matches=(prediction[:,:,2]>0)==(y[:,:,2]>0)
    spans=(prediction[:,:-1,2]<=0)&(prediction[:,1:,2]>0)
    return dict(n=len(y),examples=SAMPLES,steps=school.SPAN,rmse=float(gap.square().mean().sqrt()),
        mean_error=float(gap.mean()),peak_error=float(gap.max()),mean_pressure=float(matches.double().mean()),
        five=int((spans.sum(1)==5).sum()),points=int(gap.numel()),
        max_coefficient_change=float((measured-target.flatten(1)).abs().max()))


@torch.no_grad()
def fit(a):
    school.verify()
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Assent
    source=ck.source()
    for k in ("assent","alias_memory","prism","twin","weave","content","duet","desk",
              "fine","paperlight","flow","rimlight","word_contact","contract","rearm","fit_draft"):
        assert d["sources"][k+".py"]==source[k+".py"],k
    proof=json.loads((ck.locate(a.checkpoint).parent/"assent.json").read_bytes())
    assert proof["verified"] and fp(a.checkpoint)==proof["sha256"]
    seed=parent.core.seed
    model=Gallery(seed).eval()
    kept={k:v for k,v in parent.state_dict().items() if k!="retina.trace.weight"}
    loaded=model.load_state_dict(kept,strict=False)
    assert set(loaded.missing_keys)=={"retina.trace.weight","interval","biaspoint","enrol.cue.weight"}
    assert not loaded.unexpected_keys
    old=original(parent.retina.trace.weight)
    model.retina.trace.weight[:,:ORIGINAL].copy_(old)
    model.core.refresh()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_gallery")
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    info=dict(parent=a.checkpoint,digest=fp(a.checkpoint),seed=seed,origin=school.TRAIN+seed,
              os_input=False,device="cpu",solves=4,ridge=RIDGE,updates=0,usd=0)
    ck.record(root/"settings.json",dict(**info,config=asdict(cfg),sources=source,at=now()))
    pad=Pad("cpu")
    cases=school.practice(seed)
    assert len(cases)==192 and len({q[0] for q in cases})==192
    seen=[]
    started=time.perf_counter()
    reader=before=None
    for j in range(6):
        pack=cases[j*32:(j+1)*32]
        origin=school.TRAIN+seed+j*1009
        reader,after,page,x,line=drawscan(parent,pad,pack,origin,before,reader)
        assert not archive(after.live).any()
        before=after
        seen.append(x)
        print("practice",j+1,line,flush=True)
        ck.log(root/"optics.jsonl",line)
    x=torch.cat(seen)
    exposure=calibrate(model,pad,cases,x)
    teacher=trajectories(model,cases,x)
    for key,val in kept.items():
        assert torch.equal(val,model.state_dict()[key]),key
    assert torch.equal(old,model.retina.trace.weight[:,:ORIGINAL])
    assert all(w.isfinite().all() for w in model.parameters())
    # Direct feature solves use a separate exposure stream. Keep the
    # original optimizer/scheduler and continuation tensors unchanged.
    obj=dict(d,config=asdict(cfg),model=model.state_dict(),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(root,"u000250",obj)
    restored,result=assembly.load(pt,"cpu")
    assert type(restored) is Gallery
    for k in ("ctx","model","random","optimizer","scheduler","scene","stream_position"):
        assert ck.differences(result[k],obj[k])==0.,k
    dims=model.dimensions(model.initial(1))
    ck.record(root/"gallery.json",dict(**info,checkpoint=pt,sha256=fp(pt),dimensions=dims,verified=True,
              seconds=time.perf_counter()-started,read=192,exposure=exposure,teacher=teacher))
    print(pt,exposure,teacher,dims,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    fit(p.parse_args())
