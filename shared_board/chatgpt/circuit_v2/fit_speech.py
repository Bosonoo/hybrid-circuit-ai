"""Train the new conditional response connections in isolation on CPU.

In the deployed transition their inputs are measured light, role voltages
and physical key feedback. Here every current or key is a teacher target.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time

import torch
import torch.nn.functional as F
import checkpoint as ck
from core import VOCAB
from gamut_world import SWATCH
from page_fit import symbols
import pause_school as lesson
from speak_light import Voice,NEURONS
from trainer import now
from visit_full import fp,read,write


CONFIG=dict(n=600,eta=.006,noise=.012,clip=1.,period=100,batch=20,units=NEURONS,
            optimizer="Adam",clock="delivered",seed_base=lesson.TRAIN)
MODULES=("speak_light.py","pause_school.py","fit_speech.py")


def practice():
    alphabet=symbols()
    lines=[lesson.answer(k,j) for k in range(2) for j in range(10)]
    n=1+max(map(len,lines))
    target=torch.tensor([[alphabet.index(c) for c in s]+[0]+[-100]*(n-len(s)-1) for s in lines])
    role=torch.eye(2).repeat_interleave(10,0)
    pigment=(torch.as_tensor(SWATCH).float()/255.).repeat(2,1)
    return role,pigment,target


def updates(voice,opt,examples):
    role,rgb,target=examples
    n=len(target)
    noise=(torch.rand_like(rgb)*2.-1.)*CONFIG["noise"]
    amps=(rgb+noise).clamp(0.,1.)
    v=role.new_zeros(n,NEURONS)
    previous=v.new_zeros(n,VOCAB)
    series=[]
    for y in target.unbind(1):
        v=voice(v,role,amps,previous)
        series.append(voice.outlet(v))
        previous=F.one_hot(y.clamp_min(0),VOCAB).float()
    logits=torch.stack(series,1)
    loss=F.cross_entropy(logits.flatten(0,1),target.flatten())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(voice.parameters(),CONFIG["clip"],error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),float(norm)


@torch.no_grad()
def probe(voice,mode="normal"):
    role,rgb,target=practice()
    sizes=len(target)
    desired=target
    if mode=="exchange":
        rgb=rgb.roll(1,0)
        rgb[[0,10]]=rgb[[10,0]]
        desired=target.reshape(2,10,-1).roll(1,1).flatten(0,1)
    if mode=="perturb":
        rgb=(rgb+.011*torch.tensor([1.,-1.,1.])).clamp(0.,1.)
    v=rgb.new_zeros(sizes,NEURONS)
    contact=rgb.new_zeros(sizes,VOCAB)
    output=[]
    for _ in range(36):
        v=voice(v,role,rgb,contact)
        y=voice.outlet(v).argmax(1)
        output.append(y)
        if mode!="erase":
            contact=F.one_hot(y,VOCAB).float()
    letters=symbols()
    def decode(sequence):
        s=""
        for k in sequence:
            if k<=0:
                return s
            s+=letters[k]
        return s+"[limit]"
    rows=[]
    for i,seq in enumerate(torch.stack(output,1).tolist()):
        actual=decode(seq)
        goal=decode(desired[i].tolist())
        rows.append(dict(role=i//10,tone=i%10,wanted=goal,text=actual,ok=goal==actual))
    return dict(mode=mode,matches=sum(r["ok"] for r in rows),n=sizes,examples=rows)


def stamp(seed):
    sources=ck.source()
    settings=dict(config=CONFIG,seed=seed,sources={m:sources[m] for m in MODULES})
    return hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()


def train(a):
    ck.initialise(lesson.TRAIN+a.seed)
    model=Voice().train()
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG["eta"],foreach=False)
    data=practice()
    step=0
    starting=None
    identity=stamp(a.seed)
    if a.resume:
        z=read(a.resume,"cpu")
        assert z["stamp"]==identity and z["config"]==CONFIG
        model.load_state_dict(z["state"])
        opt.load_state_dict(z["optimizer"])
        step=z["step"]
        starting=step
        ck.restore(z["rng"],"cpu")
    if not step<a.until<=CONFIG["n"] or a.until%100:
        raise ValueError("A later 100-step boundary is required")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=a.seed,stage="voice",device="cpu",start=step,until=a.until,
              resume=a.resume,compare=a.compare,os_input=False,usd=0,stamp=identity)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),config=CONFIG,at=now()))
    then=time.perf_counter()
    record=[]
    checkpoints=[]
    while step<a.until:
        loss,norm=updates(model,opt,data)
        step+=1
        record.append(dict(step=step,loss=loss,gradient=norm))
        if step%100==0:
            probe_stats=probe(model)
            data_point=dict(step=step,config=CONFIG,seed=a.seed,stamp=identity,state=model.state_dict(),
                   optimizer=opt.state_dict(),rng=ck.rng("cpu"),scheduler="constant")
            pt=write(folder,f"u{step:06d}",data_point)
            restored=read(pt,"cpu")
            assert ck.differences(restored,data_point)==0.
            checkpoints.append(dict(step=step,sha256=fp(pt),checkpoint=pt,
                      actual=probe_stats["matches"],loss=loss))
            print(pt,"loss",round(loss,5),"self-fed",probe_stats["matches"],flush=True)
    delta=None
    if a.compare:
        other=read(a.compare,"cpu")
        delta=ck.differences(restored,other)
        assert delta==0.
    stats=[probe(model,mode) for mode in ("normal","perturb","exchange","erase")]
    ck.record(folder/"speech.json",dict(**meta,records=record,checkpoints=checkpoints,
          seconds=time.perf_counter()-then,delta=delta,practice=stats,parameters=sum(
              p.numel() for p in model.parameters())))
    print("replay gap",delta,[(q["mode"],q["matches"]) for q in stats],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--seed",type=int,required=True,choices=(1,2,3))
    cli.add_argument("--name",required=True)
    cli.add_argument("--until",type=int,default=CONFIG["n"])
    cli.add_argument("--resume")
    cli.add_argument("--compare")
    train(cli.parse_args())
