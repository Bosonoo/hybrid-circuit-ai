"""TRUEPOINT. Frozen COMPASS rollouts. No device events or teacher calls."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compass_cell import Pathway,PARENTS,MODES,SOFT
from compass_world import make,Display,d
from compass_run import school,trial,trace_key,save,setup

LAYOUT=8315419
OPTIONS=("original","identity","side","both","alphabet","alphabet_side")
GENERAL=("regular","swapped","moved","long","added","outward","reversed")
NEGATIVE=("quiet","withdraw")
TESTS=GENERAL+NEGATIVE


def scene(deck):
    assert deck in TESTS
    if deck not in ("outward","reversed"):
        return make(deck)
    data=make("regular" if deck=="outward" else "swapped")
    n=len(data["side"])
    signs=2*np.random.default_rng(LAYOUT).integers(2,size=(n//2,2,2))-1
    data["positions"]=d.BUTTONS+np.repeat(signs*np.array([8,6]),2,axis=0)
    return data


def compete(v):
    """Exactly one positive maximum survives. Ties and silence are unchanged."""
    win=v==v.amax(-1,keepdim=True)
    single=(win.sum(-1,keepdim=True)==1)&(v.amax(-1,keepdim=True)>0)
    return torch.where(single,win.to(v.dtype),v)


def optical(light):
    """Labelled 3 by 5 atlas for the optical ceiling. An unknown patch stays blank."""
    alphabet=light.new_tensor(np.stack([d.PATTERN[k].reshape(-1) for k in d.LETTERS]))/255.
    return (light.unsqueeze(-2)==alphabet).all(-1).to(light.dtype)


class Lens(Pathway):
    def __init__(self,weights,route):
        super().__init__()
        assert route in OPTIONS
        self.route=route
        self.load_state_dict(weights.state_dict(),strict=True)
        self.eval().requires_grad_(False)

    def forward(self,light,uv,intent):
        if self.route=="original":
            return super().forward(light,uv,intent)
        labels=light[:,45:75].reshape(-1,2,15)
        cap=self.learn(labels)
        read=optical(labels) if self.route.startswith("alphabet") else cap.softmax(2)
        key=compete(intent) if self.route in ("identity","both") else intent
        side=SOFT*(read*key.unsqueeze(1)).sum(2)
        on=self.go(light[:,15:30]).squeeze(-1)
        mass=side.softmax(-1)
        if self.route in ("side","both","alphabet_side"):
            mass=compete(mass)
        centre=(mass.unsqueeze(-1)*uv).sum(1)
        cursor=(light[:,79:]+1.)*light.new_tensor([31.5,17.5])
        offset=(centre-cursor)/6.
        x=torch.cat((offset,offset.tanh(),offset.norm(dim=1,keepdim=True),1.-light[:,78:79]),1)
        raw=self.hand(F.silu(self.mix(x)))
        drive=torch.cat((raw[:,:2].tanh(),raw[:,2:3].sigmoid()),1)
        return drive*on.sigmoid()[:,None],raw,cap,side,on


def config(parent):
    return dict(parent=parent,layout=LAYOUT,program=school.receipt("truepoint_run"),
                scenes={dck:d.proof(scene(dck)) for dck in TESTS},routes=list(OPTIONS))


def directory(root,arm,i):
    return root/("v2truepoint"+arm+str(i))


def sweep():
    for deck in TESTS:
        for mode in MODES:
            for route in OPTIONS:
                yield deck,mode,route,"_".join((deck,mode,route))


def run(root,arm,seed):
    core,nets,cfg=school.restore(root,arm,seed)
    previous=root/("v2compass"+arm+str(seed))
    assert school.load(previous/"settings.json")==setup(cfg,nets)
    known=school.load(previous/"complete.json")
    path=directory(root,arm,seed)
    path.mkdir(exist_ok=True)
    spec=config(school.digest(previous/"settings.json"))
    if not (path/"settings.json").exists():
        school.store(path/"settings.json",spec)
    assert school.load(path/"settings.json")==spec
    records={}
    start=time.monotonic()
    for deck,mode,route,name in sweep():
        loc=path/(name+".json")
        tape=loc.with_suffix(".npz")
        if not loc.exists():
            data=scene(deck)
            net=Lens(nets[mode],route)
            assert school.raw_weights(nets[mode])==school.raw_weights(net)
            t=time.monotonic()
            trace,restart=trial(core,net,data,mode,"normal")
            save(tape,trace)
            school.store(loc,dict(deck=deck,mode=mode,route=route,key=trace_key(trace),replay=restart,
                  code=school.signature(spec),trace=school.digest(tape),seconds=time.monotonic()-t))
        rec=school.load(loc)
        assert rec["code"]==school.signature(spec) and rec["trace"]==school.digest(tape)
        assert rec["replay"]==3
        if route=="original" and deck not in ("outward","reversed"):
            old=previous/("_".join((deck,mode,"normal"))+".json")
            assert school.digest(old)==known[old.stem] and school.load(old)["key"]==rec["key"]
        records[name]=school.digest(loc)
        if mode=="held" and route==OPTIONS[-1]:
            print(arm,seed,deck,len(records),round(time.monotonic()-start,2),flush=True)
    assert school.old.compare(core)==cfg["parent"]
    final=path/"complete.json"
    if not final.exists():
        school.store(final,records)
    assert school.load(final)==records


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
