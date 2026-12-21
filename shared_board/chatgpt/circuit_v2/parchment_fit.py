"""Training on observed counterfactual outcomes. Everything except the return path is frozen."""
import argparse
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from earmarkr_fit import (actors,folder as source,settings as parent,MODELS,digest,sig,read,
             save,weights,assign,raw_weights,atomic,proof,setup,check as verify,old)
from earmark_run import TEMPERATURE,THRESHOLD
from parchment_cases import (SEED,LESSONS,UPDATES,BATCH,FEE,KINDS,PHASES,PANELS,sheets,plan)
from parchment_cell import View,Readiness,attach
from parchment_paths import branches,signal

LOCK="374228c109adc81afde7ad3902e6b63508171376f1a7ced8cb851d274de23b0f"


def folder(h,a,i):
    return h/("v2parchment"+a+str(i))


def init(kind,i):
    setup("cpu",SEED+i)
    field=Readiness(kind)
    opt=torch.optim.AdamW(field.parameters(),lr=.003,betas=(.9,.98),weight_decay=.002,foreach=False)
    return field,opt


def config(h,a,i):
    src=source(h,a,i)
    prev=parent(h,a,i)
    assert prev==read(src/"settings.json")
    weight=verify(src,"linked",prev)
    assert read(src/"result.json")["linked"]==sig(weight)
    field,_=init("signal",i)
    return dict(arm=a,seed=i,lock=LOCK,original=sig(prev),parent=weight["parameters"],
          original_result=digest(src/"result.json"),starting=raw_weights(field),added=old.count(field),
          persistent=0,temperature=TEMPERATURE,gate=THRESHOLD,price=FEE,lessons=LESSONS,
          updates=UPDATES,batch=BATCH,lr=.003,decay=.002,clip=1.,beta1=.9,beta2=.98,
          order=proof(torch.from_numpy(plan(i))),engine=str(torch.__version__),
          code={k:digest(Path(__file__).with_name(k+".py")) for k in ("parchment_cases",
               "parchment_paths","parchment_fit","parchment_cell","earmarkr_fit","earmark_run",
               "earmark_cell","surpriser_cell","ownvoice_run","notepad_course","daybook_cell")})


def training_inputs(trees):
    rows=[q for x in trees for q in x["choices"]]
    features=View(*(torch.cat([signal(q)[j] for q in rows]) for j in range(3)))
    cost=torch.tensor([q["paper"]-q["solo"]-FEE for q in rows])
    assert len(rows)==4*LESSONS and torch.isfinite(cost).all()
    return features,cost


def lesson(h,a,i,cfg):
    p=folder(h,a,i)
    dest=p/"lesson"
    dest.mkdir(exist_ok=True)
    drills,_,seal=sheets(h)
    assert seal==cfg["lock"]
    actor=None
    signatures=[]
    trees=[]
    with torch.inference_mode():
        for j,r in enumerate(drills):
            path=dest/("case%02d.json"%j)
            key=sig([sig(cfg),j,r])
            if not path.exists():
                if actor is None:
                    models,atlas,_=actors(h,a,i)
                    actor=models["linked"]
                    assert raw_weights(actor.net.field)==cfg["parent"]
                started=time.monotonic()
                result=branches(actor,atlas,r,i,j,"lesson")
                assert result["start"]["accepted"]
                save(path,dict(stamp=key,j=j,seconds=time.monotonic()-started,**result))
            z=read(path)
            assert z["j"]==j and z["stamp"]==key and z["start"]["accepted"]
            signatures.append(digest(path))
            trees.append(z)
            if j%8==7:
                print(a,i,j+1,flush=True)
    features,cost=training_inputs(trees)
    n=len(cost)
    record=dict(settings=sig(cfg),records=signatures,count=n,helps=int((cost>0).sum()),
            harms=int((cost<-.5).sum()),activity=[proof(x.contiguous()) for x in (*features,cost)])
    save(p/"practice.json",record)
    return features,cost


def alter(sample,kind):
    if kind=="shuffled":
        # Shift before minibatch selection, across both prompt and history.
        sample=sample._replace(confidence=torch.roll(sample.confidence,31,0))
    return sample


def update(net,optimizer,data,margin,index,j):
    features=View(*(x[index] for x in data))
    gain=margin[index]
    new,logit=net(features)
    if j==1:
        assert torch.equal(new,features.menu)
    loss=(gain.abs()*F.binary_cross_entropy_with_logits(logit,(gain>0.).float(),reduction="none")).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    before=float(net.join.weight.grad.norm())
    signal=float(net.join.weight.grad[:,-9:].norm())
    out=float(net.returning.weight.grad.norm())
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    optimizer.step()
    return dict(step=j,loss=float(loss.detach()),norm=float(norm),features=before,signs=signal,
           returning=out,hash=raw_weights(net),size=len(index))


def check(p,mode,cfg):
    dest=p/mode
    rec=read(dest/"result.json")
    assert rec["stamp"]==sig([cfg,mode]) and rec["updates"]==UPDATES
    assert rec["weights"]==digest(dest/"parameters.f32")
    assert rec["trail"]==digest(dest/"training.json")
    assert rec["checkpoint"]==digest(dest/"restart100.pt")
    assert rec["course"]==digest(p/"practice.json")
    assert rec["replayed"]==10
    return rec


def fit(p,kind,cfg,features,margin):
    work=p/kind
    work.mkdir(exist_ok=True)
    if (work/"result.json").exists():
        return check(p,kind,cfg)
    i=cfg["seed"]
    start=time.monotonic()
    data=alter(features,kind)
    index=torch.from_numpy(plan(i))
    net,opt=init(kind,i)
    assert raw_weights(net)==cfg["starting"]
    key=sig([cfg,kind])
    file=work/"restart100.pt"
    trail=[]
    for j in range(1,111):
        trail.append(update(net,opt,data,margin,index[j-1],j))
        if j==100 and not file.exists():
            rest=dict(key=key,step=j,net=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state())
            atomic(file,lambda tmp:torch.save(rest,tmp))
    net,opt=init(kind,i)
    saved=torch.load(file,map_location="cpu",weights_only=True)
    assert saved["key"]==key and saved["step"]==100
    net.load_state_dict(saved["net"])
    opt.load_state_dict(saved["opt"])
    torch.set_rng_state(saved["rng"])
    assert raw_weights(net)==trail[99]["hash"]
    for j in range(101,111):
        assert update(net,opt,data,margin,index[j-1],j)==trail[j-1]
    for j in range(111,UPDATES+1):
        trail.append(update(net,opt,data,margin,index[j-1],j))
    assert trail[0]["features"]==0. and trail[0]["returning"]>0.
    assert trail[1]["features"]>0. and (trail[1]["signs"]==0.)==(kind=="context")
    path=work/"parameters.f32"
    if not path.exists():
        weights(path,net)
    assert raw_weights(net)==digest(path)==trail[-1]["hash"]
    save(work/"training.json",trail)
    save(work/"result.json",dict(stamp=key,course=digest(p/"practice.json"),
               checkpoint=digest(file),updates=len(trail),weights=digest(path),
               trail=digest(work/"training.json"),replayed=10,proof=sig(trail[100:110]),
               seconds=time.monotonic()-start))
    return check(p,kind,cfg)


def restore(p,kind,cfg):
    result=check(p,kind,cfg)
    assert sig(result)==read(p/"result.json")[kind]
    net,_=init(kind,cfg["seed"])
    assign(p/kind/"parameters.f32",net)
    assert raw_weights(net)==result["weights"]
    return net.eval().requires_grad_(False)


def run(h,a,i):
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    material=lesson(h,a,i,cfg)
    values={k:sig(fit(p,k,cfg,*material)) for k in KINDS}
    save(p/"result.json",values)
    for k in KINDS:
        restore(p,k,cfg)
    print(a,i,cfg["added"],read(p/"practice.json")["helps"],read(p/"practice.json")["harms"])


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("h",type=Path)
    q.add_argument("a",choices=MODELS)
    q.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(q.parse_args()))
