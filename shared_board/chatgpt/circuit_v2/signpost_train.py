"""Matched demonstration learning for SIGNPOST. Global weights freeze after fitting."""
from pathlib import Path
import json
import argparse
import time
import sys
from hashlib import sha256

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import numpy as np

from signpost_world import material,generate,lock,stamp,SALT,PRACTICE,BATCH
from signpost_cell import KINDS,SIZE,GAIN,Stamp
from book_train import store,signature,digest,assign,weights,setup,count,atomic
from quarters_train import raw_weights
from compass_train import restore as hand_source

LOCK="6aebba8a53200700908b02e91b8f5dd62e254c38abacfba9e3bbc64c8fe01cde"
STEPS=1600
LR=.003
WD=.01
BETAS=(.9,.98)
FIXED=7192137


def files():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in (
           "signpost_world","signpost_cell","signpost_train","compass_train",
           "compass_cell","district_world","book_train","quarters_train")}


def directory(root,kind,seed):
    return root/("v2signpost"+kind+str(seed))


def build(kind,i):
    setup("cpu",FIXED+i)
    return Stamp(kind)


def settings(kind,i,hand,carried):
    net=build(kind,i)
    assert signature(lock())==LOCK
    used=sum(p.numel() for x in (hand.go,hand.mix,hand.hand) for p in x.parameters())
    return dict(kind=kind,seed=i,model=raw_weights(net),count=count(net),width=SIZE,gain=GAIN,
          state=SIZE*2+2,steps=STEPS,lr=LR,wd=WD,betas=list(BETAS),clip=1.,
          choices=6,practice=PRACTICE,course=SALT,init=FIXED,batch=BATCH,holdout=LOCK,
          parent=signature(carried),hand=raw_weights(hand),fixed=used,unused=sum(p.numel() for p in hand.parameters())-used,
          code=files(),engine=str(torch.__version__))


def sample(train,i,step):
    # Addressable batches avoid a hidden sampler position on restore.
    items=generate(train,np.random.default_rng([SALT,step,i]))
    picked,marks,probe,truth=map(torch.from_numpy,items)
    return (picked.float(),marks.float(),probe.float()),truth,stamp(*items)


def learn(net):
    return torch.optim.AdamW(net.parameters(),lr=LR,betas=BETAS,weight_decay=WD,foreach=False)


def update(train,net,opt,i,j):
    inputs,y,deck=sample(train,i,j)
    opt.zero_grad(set_to_none=True)
    pred=net.examples(*inputs)
    loss=F.cross_entropy(pred.reshape(-1,2),y.flatten())
    assert torch.isfinite(loss)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    assert all(p.grad is not None for p in net.parameters())
    opt.step()
    correct=(pred.detach().argmax(2)==y).sum(1).tolist()
    return dict(step=j,course=deck,loss=loss.item(),norm=grad.item(),correct=correct,
                parameters=raw_weights(net))


def reopen(p,cfg):
    s=torch.load(p,map_location="cpu",weights_only=True)
    assert s["at"]==100 and s["settings"]==signature(cfg)
    net=build(cfg["kind"],cfg["seed"])
    net.load_state_dict(s["model"])
    optimizer=learn(net)
    optimizer.load_state_dict(s["optimizer"])
    torch.set_rng_state(s["rng"])
    return net,optimizer


def run(root,kind,i):
    _,hands,carried=hand_source(root,"both",i)
    base=directory(root,kind,i)
    base.mkdir(exist_ok=True)
    cfg=settings(kind,i,hands["held"],carried)
    config=base/"settings.json"
    if config.exists():
        assert json.loads(config.read_bytes())==cfg
    else:
        store(config,cfg)
    if (base/"result.json").exists():
        restore(root,kind,i)
        return
    t=time.monotonic()
    deck=material()[0]
    net=build(kind,i)
    opt=learn(net)
    assert raw_weights(net)==cfg["model"]
    snap=base/"save100.pt"
    history=[]
    for j in range(1,111):
        history.append(update(deck,net,opt,i,j))
        if j==100:
            if not snap.is_file():
                data=dict(at=j,settings=signature(cfg),model=net.state_dict(),optimizer=opt.state_dict(),
                          rng=torch.get_rng_state())
                atomic(snap,lambda f:torch.save(data,f))
    new,op=reopen(snap,cfg)
    assert raw_weights(new)==history[99]["parameters"]
    for j in range(101,111):
        assert update(deck,new,op,i,j)==history[j-1]
    assert raw_weights(new)==raw_weights(net)
    for j in range(111,STEPS+1):
        history.append(update(deck,new,op,i,j))
        if j%400==0:
            print("SIGNPOST",kind,i,j,round(history[-1]["loss"],5),round(time.monotonic()-t,1),flush=True)
    path=base/"parameters.f32"
    if not path.exists():
        weights(path,new)
    tag=digest(path)
    assert tag==history[-1]["parameters"]
    store(base/"result.json",dict(settings=signature(cfg),steps=history,exact=list(range(101,111)),
             course=signature([v["course"] for v in history]),parameters=tag,
             save=digest(snap),seconds=time.monotonic()-t))


def restore(root,kind,i):
    _,hands,carried=hand_source(root,"both",i)
    hand=hands["held"]
    cfg=settings(kind,i,hand,carried)
    base=directory(root,kind,i)
    assert json.loads((base/"settings.json").read_bytes())==cfg
    done=json.loads((base/"result.json").read_bytes())
    assert done["settings"]==signature(cfg) and done["exact"]==list(range(101,111))
    assert digest(base/"save100.pt")==done["save"]
    net=build(kind,i)
    assert len(done["steps"])==STEPS
    p=base/"parameters.f32"
    assert digest(p)==done["parameters"]==done["steps"][-1]["parameters"]
    assign(p,net)
    assert raw_weights(net)==done["parameters"]
    return net.eval().requires_grad_(False),hand,cfg


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    for k in KINDS:
        run(args.root,k,args.seed)
