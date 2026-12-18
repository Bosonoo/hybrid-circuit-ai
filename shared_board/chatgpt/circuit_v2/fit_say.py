"""Fitted word-boundary currents and matched laboratory controls.

All sentence tests in this script are from practice character stimulation.
No returned count here is a scored mouse, key or visual-language success.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
from collections import Counter,namedtuple
import hashlib
import json
import time

import torch
from torch import nn
import torch.nn.functional as F
import assembly
import checkpoint as ck
from core import VOCAB
from fit_pending import direct
from gamut_world import SWATCH
from independent import Independent
from paper_window import Pad
from recital import TRACE,confidence,fresh
from say import CONFIRM,PORTS,Sentence,send
import say_school as school
from trainer import now
from visit_full import write,read,fp


CONFIG=dict(lr=.0035,n=600,clip=1.,optimizer="Adam",batch=[12,12,12,12,16],
            units=TRACE,rival=96,origin=school.TRAIN,criterion=CONFIRM)
FROZEN={
    "train": "c91bbcc210f481c6d4b45f4f38ec49ceaea561f736caf8ec85510c3dee2a8bd5",
    "held": "dd7850e2e9e69f0b18bcb35d6fe0d25c56cfd9aa15168b5a3b3a536788f4fdc8",
    "new": "0521e14820a226efd62e72a9c445d69d73d374709d24a89782858700eb354223",
    "combine": "db381c0fc3ae5208884da9764feaa13275edfe36c4c0c42e6b5fb434560ddfc1",
    "guard": "088dca901f8188134f30843eab09d13581a09da959ed44ba83d36c51d14a92d5"
}
MODULES=("say.py","say_school.py","fit_say.py","recital.py","independent.py")
Series=namedtuple("Series","drive length trace label bound")


class Comparator(nn.Module):
    """Only the direct study uses this control. Never part of the policy."""
    units=CONFIG["rival"]

    def __init__(self):
        super().__init__()
        self.inlet=nn.GRUCell(PORTS,self.units)
        self.outlet=nn.Linear(self.units,5)

    def forward(self,stimulus,voltage):
        return self.inlet(stimulus,voltage)


def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def cases():
    data=school.build()
    assert {k:school.fingerprint(v) for k,v in data.items()}==FROZEN
    return data


@torch.no_grad()
def series(net,pad,rows):
    m=max(len(s) for s,*_ in rows)
    codes=torch.tensor([pad.encode(s)+[0]*(m-len(s)) for s,*_ in rows])
    valid=torch.tensor([len(s) for s,*_ in rows])
    role=torch.tensor([k if k>=0 else 4 for _,k,*_ in rows])
    r=fresh(torch.zeros(len(rows),1))
    events=[]
    masks=[]
    for index,t in enumerate(codes.unbind(1)):
        current=F.one_hot(t,VOCAB).float()
        x,end,r=send(net,r,current,(index<valid)[:,None])
        events.append(x)
        masks.append(end[:,0])
    active=torch.stack(masks,1)
    size=active.sum(1)
    assert size.min()>=1
    positions=active.long().cumsum(1)-1
    drive=torch.zeros(len(rows),int(size.max()),PORTS)
    drive[active.nonzero()[:,0],positions[active]]=torch.stack(events,1)[active]
    check=direct(net,pad,rows)
    assert ck.differences(check,r)==0.
    bound=torch.ones(len(rows),dtype=torch.bool)
    for i,(s,c,j,k) in enumerate(rows):
        if c==0:
            target=torch.as_tensor(SWATCH[j]).float()/255.
            bound[i]=(r.noun[i,k]>.5)&(r.noun[i].sum()<1.01)&(r.pigment[i,0]>.5)&(
                         (r.pigment[i,1:]-target).norm()<.10)
    return Series(drive,size,r.line,role,bound)


def stimuli(parent,data):
    pad=Pad("cpu")
    return {k:series(parent,pad,rows) for k,rows in data.items()}


def output(net,x,length):
    v=x.new_zeros(len(x),net.units)
    for i,frame in enumerate(x.unbind(1)):
        v=torch.where((length>i)[:,None],net(frame,v),v)
    return net.outlet(v)


def draw(dataset):
    g=torch.Generator().manual_seed(CONFIG["origin"]+dataset["seed"]+3041)
    picks=[]
    for k,size in enumerate(CONFIG["batch"]):
        idx=(dataset["train"].label==k).nonzero()[:,0]
        picks.append(idx[torch.randint(len(idx),(CONFIG["n"],size),generator=g)])
    return torch.cat(picks,1)


def adjust(model,opt,z,index):
    x=z.drive[index]
    result=output(model,x,z.length[index])
    loss=F.cross_entropy(result,z.label[index])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    total=torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG["clip"],error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),float(total)


def nearest(training,z):
    d=torch.cdist(z.trace,training.trace)
    distance,i=d.min(1)
    accepted=(distance<=.020)&(z.trace.norm(dim=1)>.03)
    return torch.where(accepted,training.label[i],4)


def predictions(net,z):
    logits=output(net,z.drive,z.length)
    strength,kind=logits.softmax(1).max(1)
    return torch.where(strength>=CONFIRM,kind,4),strength


def detail(rows,z,kind,confidence=None):
    actual=z.label
    ok=(kind==actual)&z.bound
    physical=(kind==1)|(kind==2)
    bad=physical&(kind!=actual)
    groups={}
    for j,name in enumerate(school.ROLES):
        here=actual==j
        groups[name]=int((here&ok).sum())
        groups[name+"_n"]=int(here.sum())
    errors=[]
    for j in (~ok).nonzero()[:,0].tolist():
        errors.append(dict(text=rows[j][0],expected=school.ROLES[actual[j]],
                heard=school.ROLES[kind[j]],bind=bool(z.bound[j]),
                confidence=float(confidence[j]) if confidence is not None else None))
    return dict(n=len(rows),complete=int(ok.sum()),**groups,release=int(physical.sum()),
        wrong_release=int(bad.sum()),false_change=int(((kind==1)&(actual!=1)).sum()),
        false_keep=int(((kind==2)&(actual!=2)).sum()),binding_miss=int((~z.bound).sum()),
        errors=errors)


def gate(rows):
    held=rows["held"]
    new=rows["new"]
    combine=rows["combine"]
    eligible=(held["complete"]==held["n"] and new["ask"]>=18 and new["hold"]==12
            and new["change"]==new["keep"]==2 and
            all(combine[k]>=.9*combine[k+"_n"] for k in school.ROLES[:-1]) and
            not any(z["wrong_release"] for z in rows.values()))
    return bool(eligible)


@torch.no_grad()
def report(model,parent,data,sets,method):
    scores={tag:{} for tag in [method,"fixed","nearest"]}
    for label,rows in data.items():
        z=sets[label]
        guess,p=predictions(model,z)
        old,_=confidence(z.trace,parent.turn_basis)
        original=torch.where(old.any(1),old.long().argmax(1),4)
        scores[method][label]=detail(rows,z,guess,p)
        scores["fixed"][label]=detail(rows,z,original)
        scores["nearest"][label]=detail(rows,z,nearest(sets["train"],z))
    return dict(scores=scores,passes={k:gate(v) for k,v in scores.items()})


def train(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    assert type(parent) is Independent
    src=ck.source()
    for m in ("recital","pending","witness","independent","speak_light"):
        assert src[m+".py"]==d["sources"][m+".py"]
    source_digest=fp(a.checkpoint)
    original=json.loads((ck.locate(a.checkpoint).parent/"independent.json").read_bytes())
    assert original["verified"] and original["sha256"]==source_digest
    data=cases()
    sets=stimuli(parent,data)
    plan=draw(dict(seed=seed,**sets))
    plan_hash=hashlib.sha256(plan.numpy().astype("<i8").tobytes()).hexdigest()
    ck.initialise(school.TRAIN+seed)
    model=(Sentence() if a.method=="circuit" else Comparator()).train()
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG["lr"],foreach=False)
    stamp=fingerprint(dict(config=CONFIG,seed=seed,method=a.method,source=source_digest,cases=FROZEN,
                   plan=plan_hash,sources={m:src[m] for m in MODULES}))
    step=0
    if a.resume:
        z=read(a.resume,"cpu")
        assert z["stamp"]==stamp and z["config"]==CONFIG
        model.load_state_dict(z["state"])
        opt.load_state_dict(z["optimizer"])
        step=z["step"]
        ck.restore(z["rng"],"cpu")
    if not step<a.until<=CONFIG["n"] or a.until%100:
        raise ValueError("Require a later 100-step boundary")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,method=a.method,stage="say_contact",device="cpu",
             parent=a.checkpoint,digest=source_digest,start=step,until=a.until,resume=a.resume,
             compare=a.compare,units=model.units,parameters=sum(p.numel() for p in model.parameters()),
             plan=plan_hash,cases=FROZEN,os_input=False,usd=0,privileged=True,stamp=stamp)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=CONFIG))
    start=time.perf_counter()
    checkpoints=[]
    stats=[]
    while step<a.until:
        loss,norm=adjust(model,opt,sets["train"],plan[step])
        step+=1
        stats.append(dict(step=step,loss=loss,gradient=norm))
        if step%100==0:
            record=dict(step=step,state=model.state_dict(),optimizer=opt.state_dict(),
                scheduler="constant",config=CONFIG,rng=ck.rng("cpu"),stamp=stamp,seed=seed,
                method=a.method,source=source_digest,plan=plan_hash)
            pt=write(folder,f"u{step:06d}",record)
            reloaded=read(pt,"cpu")
            assert ck.differences(record,reloaded)==0.
            checkpoints.append(dict(step=step,checkpoint=pt,loss=loss,sha256=fp(pt)))
            print(pt,round(loss,6),flush=True)
    seconds=time.perf_counter()-start
    delta=None
    if a.compare:
        assert a.resume
        delta=ck.differences(reloaded,read(a.compare,"cpu"))
        assert delta==0.,delta
    result=report(model.eval(),parent,data,sets,a.method) if step==CONFIG["n"] else {}
    ck.record(folder/"say_fit.json",dict(**meta,updates=stats,checkpoints=checkpoints,
             seconds=seconds,delta=delta,**result))
    if result:
        for name,r in result["scores"].items():
            print(name,result["passes"][name],
                  [(k,v["complete"],v["n"],v["wrong_release"]) for k,v in r.items()],flush=True)
    else:
        print("max gap",delta,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--method",choices=("circuit","gru"),required=True)
    p.add_argument("--until",type=int,default=CONFIG["n"])
    p.add_argument("--resume")
    p.add_argument("--compare")
    train(p.parse_args())
