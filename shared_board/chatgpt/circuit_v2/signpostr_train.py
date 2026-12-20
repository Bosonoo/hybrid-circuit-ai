"""Same practice as SIGNPOST except for the transient contrast key."""
from pathlib import Path
import json
import argparse
import time
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from signpost_world import material
from signpost_train import (store,signature,digest,assign,weights,setup,atomic,
                        KINDS,STEPS,FIXED,raw_weights,hand_source,learn,update,
                        settings as previous,files as first_files,directory as first_dir)
from signpostr_world import both_decks,Contrast

SEAL="40b166e81ebe096255b43722a48f1cd4ad8d307b1dc2f8ab003fa0bee06f3373"


def files():
    older=first_files()
    return dict(**older,**{k:digest(Path(__file__).with_name(k+".py")) for k in (
                    "signpostr_train","signpostr_world")})


def directory(root,kind,i):
    return root/("v2signpostr"+kind+str(i))


def build(kind,i):
    setup("cpu",FIXED+i)
    return Contrast(kind)


def settings(kind,i,hand,carried):
    meta=previous(kind,i,hand,carried)
    assert signature(both_decks())==SEAL
    return dict(meta,code=files(),fresh=SEAL)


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
            print("SIGNPOSTR",kind,i,j,round(history[-1]["loss"],5),round(time.monotonic()-t,1),flush=True)
    path=base/"parameters.f32"
    if not path.exists():
        weights(path,new)
    prior=json.loads((first_dir(root,kind,i)/"result.json").read_bytes())
    assert prior["course"]==signature([v["course"] for v in history])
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
