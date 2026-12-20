"""Freeze the original live BOOKPLATE arm. Fit four small action-current comparisons."""
import argparse
from pathlib import Path
import io
import time
from hashlib import sha256
import sys
import json
import math
import torch
from torch.nn import functional as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_train import signature,weights,digest,assign,store,count,setup
from quarters_train import raw_weights
from bookplate_train import restore as prior,FAMILIES
from bookplate_world import Reading
from bookplate_run import line,codes
from bookplate_cell import THRESHOLD
from motive_cases import course,world,lock,COURSES,RULES
from motive_cell import Listener,Goal,GAIN,SIZE,optical,last_voltage

LOCK="0bb9baf5e32557a37abd54cefc6db6a53a06d1c97230853bb98b1af3e5c3b7f8"
FIRST=4763491
BS=48
EPOCHS=16
N=1536
UPDATES=N*EPOCHS//BS
RATE=.004
DECAY=.01


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
        ("motive_cases","motive_cell","motive_train","bookplate_cell","bookplate_train","bookplate_world")}


def new(seed):
    torch.manual_seed(FIRST+seed)
    return Goal()


def order(seed):
    gen=torch.Generator().manual_seed(FIRST+2981+seed)
    return torch.cat([torch.randperm(N,generator=gen) for i in range(EPOCHS)]).view(-1,BS)


def settings(family,seed,origin):
    return dict(family=family,seed=seed,origin=origin,seed0=FIRST,rows=N,lr=RATE,decay=DECAY,clip=1.,
            steps=UPDATES,epochs=EPOCHS,batch=BS,threshold=THRESHOLD,count=count(new(seed)),
            initial=raw_weights(new(seed)),order=sha256(order(seed).numpy().tobytes()).hexdigest(),
            gain=GAIN,cells=SIZE,leak=1.,engine=str(torch.__version__),device="cpu",lock=LOCK,code=source())


def first(actor,frame):
    visible=line(actor.w,frame,68)
    assert visible is not None
    return visible,torch.tensor([0,1,*actor.port.encode(visible),3])


@torch.no_grad()
def stimuli(actor,bank,style,examples):
    body=actor.net.net
    ids=[]
    seen=sha256()
    words=0
    for d in examples:
        rgb=Reading(bank,world(style,d),d["prompt"]).frame()
        raw,x=first(actor,rgb)
        assert np.array_equal(raw,codes(d["prompt"]))
        ids.append(x)
        words+=len(x)
        seen.update(x.numpy().tobytes())
    # Padding is always strictly after the final token. No label, group
    # index, future intent or true target coordinate is available here.
    seq=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=4)
    features=[]
    for x in seq.split(32):
        v,_=last_voltage(body,x,body.initial(len(x)))
        features.append(optical(body,actor.net.reader.shape,x,v,"live").detach())
    observations=torch.cat(features)
    assert observations.shape[:2]==seq.shape
    return observations,seq>=8,dict(examples=len(ids),units=words,maximum=max(map(len,ids)),
       checksum=seen.hexdigest(),signal=sha256(observations.numpy().tobytes()).hexdigest())


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=RATE,weight_decay=DECAY)


def update(model,opt,x,valid,y,indices,method):
    opt.zero_grad(set_to_none=True)
    val=model(x[indices],valid[indices],method)
    loss=F.cross_entropy(val,y[indices])
    loss.backward()
    grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
    size=float(model.rates.weight.grad.norm())
    opt.step()
    assert math.isfinite(float(loss.detach())) and math.isfinite(grad) and math.isfinite(size)
    return dict(loss=float(loss.detach()),grad=grad,rate_grad=size,
                right=int((val.detach().argmax(1)==y[indices]).sum()))


def train(root,model,inputs,seed,style,method,cfg,meta):
    x,valid,y=inputs
    opt=optimizer(model)
    assert raw_weights(model)==cfg["initial"]
    steps=order(seed)
    log=[]
    restarted=[]
    start=time.monotonic()
    for step,q in enumerate(steps,1):
        a=update(model,opt,x,valid,y,q,method)
        log.append(dict(step=step,**a))
        if step==100:
            mid=io.BytesIO()
            torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),mid)
            mid.seek(0)
            bank=torch.load(mid,map_location="cpu",weights_only=True)
            twin=new(seed)
            twin.load_state_dict(bank["net"])
            alt=optimizer(twin)
            alt.load_state_dict(bank["opt"])
            torch.set_rng_state(bank["rng"])
        if 100<step<=110:
            b=update(twin,alt,x,valid,y,q,method)
            assert a==b
            assert all(torch.equal(p,t) for p,t in zip(model.parameters(),twin.parameters(),strict=True))
            for l,r in zip(opt.state.values(),alt.state.values(),strict=True):
                assert set(l)==set(r) and all(torch.equal(l[k],r[k]) for k in l)
            restarted.append(step)
    assert len(log)==UPDATES and log[0]["rate_grad"]>0.
    end=time.monotonic()-start
    file=root/(style+method+".f32")
    if file.exists():
        assert digest(file)==raw_weights(model)
    else:
        weights(file,model)
    assert raw_weights(model)==digest(file)
    return dict(settings=signature(cfg),study=style,method=method,train=meta,
        sha=raw_weights(model),restart=restarted,seconds=end,updates=log)


def load(p):
    return json.loads(p.read_bytes())


def fit(root,family,seed):
    setup("cpu",FIRST+seed)
    assert lock()==LOCK
    actor,bank,origin=prior(root,family,seed,"live")
    cfg=settings(family,seed,origin)
    path=root/("v2motivefit"+family+str(seed))
    path.mkdir(exist_ok=True)
    if not (path/"settings.json").is_file():
        store(path/"settings.json",cfg)
    assert load(path/"settings.json")==cfg
    for style in COURSES:
        data=None
        for method in RULES:
            tag=style+method
            done=path/(tag+".json")
            if done.exists():
                doc=load(done)
                assert doc["settings"]==signature(cfg) and doc["sha"]==digest(path/(tag+".f32"))
                continue
            if data is None:
                t=time.monotonic()
                examples=list(course(seed,style))
                x,m,meta=stimuli(actor,bank,style,examples)
                y=torch.tensor([d["intent"] for d in examples])
                meta.update(course=signature(examples),seconds=time.monotonic()-t)
                data=(x,m,y)
            record=train(path,new(seed),data,seed,style,method,cfg,meta)
            print(family,seed,tag,record["sha"],round(record["seconds"],1),flush=True)
            store(done,record)
    assert raw_weights(actor.net.net)==origin["language"]["language"]["sha256"]
    assert raw_weights(actor.net.reader)==origin["hash"]


def restored(root,family,i,style,method):
    actor,bank,origin=prior(root,family,i,"live")
    cfg=settings(family,i,origin)
    path=root/("v2motivefit"+family+str(i))
    assert load(path/"settings.json")==cfg and style in COURSES and method in RULES
    stamp=load(path/(style+method+".json"))
    assert stamp["settings"]==signature(cfg)
    g=new(i)
    f=path/(style+method+".f32")
    assign(f,g)
    assert digest(f)==raw_weights(g)==stamp["sha"]
    actor.net=Listener(actor.net,g,method)
    actor.net.eval().requires_grad_(False)
    return actor,bank,dict(study=style,method=method,origin=origin,weights=stamp["sha"],settings=signature(cfg))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    fit(a.root,a.family,a.seed)
