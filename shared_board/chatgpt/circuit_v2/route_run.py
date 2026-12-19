"""Registered address revision and independent deck by initialisation check."""
import argparse
from hashlib import sha256
from pathlib import Path
import io
import json
import sys
import time
import random
import numpy as np

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import parcel_world as w
from parcel_route import Routed
from parcel_cell import Parcel,State
from parcel_train import setup,material,chunk,check_temperature
from parcel_eval import paused,predict,assess,copies,swap


def cases(kind,new):
    if not new:
        return w.deck(kind)
    r=random.Random(1831099+3083*w.SETS.index(kind))
    n=12 if kind=="long" else 4
    return [w.story(r,kind,n,w.HELD,True) for _ in range(w.PAIR_N)]


def load(p):
    return json.loads(p.read_text())


def stamp(p):
    return sha256(p.read_bytes()).hexdigest()


def write(p,info):
    with p.open("x") as f:
        json.dump(info,f,allow_nan=False)


def name(root,arm,model,i,j):
    return root/("v2route"+arm+model.lower()+str(i)+str(j))


def fit(root,arm,model,i,j):
    setup(i)
    assert arm in ("tied","cross") and not (arm=="cross" and i==j)
    home=name(root,arm,model,i,j)
    home.mkdir()
    base=root/("v2parcelschool"+str(j))
    params=load(root/("v2parcel"+model.lower()+str(j))/"settings.json")
    assert load(base/"cases.json")==params["school"]
    ctor=Routed if arm=="tied" else Parcel
    net=ctor(model).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.0025,capturable=True,foreach=True)
    size=sum(p.numel() for p in net.parameters())
    assert abs(size-params["params"])<.01*params["params"]
    config=dict(arm=arm,form=model,seed=i,deck=j,params=size,original=params,
                files={file:stamp(Path(__file__).with_name(file+".py")) for file in
                       ("parcel_route","route_run","parcel_cell","parcel_train","parcel_world","parcel_eval")})
    write(home/"settings.json",config)
    for f in params["code"]:
        assert params["code"][f]==config["files"][Path(f).stem]
    records=[]
    report=[]
    started=time.perf_counter()
    for stage in params["school"]["stages"]:
        data=material(base,stage)
        chunk(net,opt,data,records,"cuda",True,True,stage["start"],report)
        del data
        through=len(report)
        assert through==stage["end"]
        with (home/("u"+str(through)+".pt")).open("xb") as f:
            torch.save(dict(config=config,net=net.state_dict(),optimizer=opt.state_dict(),
                            through=through,records=records,report=report),f)
    write(home/"training.json",dict(through=through,seconds=time.perf_counter()-started,
                                     records=records,model=stamp(home/"u2400.pt")))


@torch.no_grad()
def inspect(m,x,gold):
    t=torch.from_numpy(x)
    y=torch.from_numpy(gold)
    s,p=paused(m,t)
    out=predict(m,s,p)
    buf=io.BytesIO()
    torch.save((m.state_dict(),tuple(s)),buf)
    buf.seek(0)
    d,v=torch.load(buf,weights_only=True)
    clone=type(m)(m.form)
    clone.load_state_dict(d)
    cont=predict(clone,State(*v),p)
    assert torch.equal(out,cont)
    r=assess(out,y)
    del r["valid"]
    zero=predict(m,s._replace(bank=torch.zeros_like(s.bank)),p)
    turn=predict(m,s._replace(bank=swap(s.bank)),p)
    ans=assess(turn,swap(y))
    r.update(erased=assess(zero,y)["complete"],turned=ans["complete"],
             addressed=ans["names"],state_restore=0,inputs=w.mark(x),answers=w.mark(gold))
    if isinstance(m,Routed):
        # Diagnostic only. The noun inventory never enters training or inference.
        words=torch.tensor([w.letter_codes(z) for z in w.OBJECTS],dtype=torch.uint8)
        match=(t[...,None,:]==words).all(-1).any(-1)
        assert (match.sum(-1)==1).all()
        _,_,a=m.listen(t)
        used=match.gather(-1,a.argmax(-1,keepdim=True))
        r.update(selected=int(used.sum()),lines=used.numel(),mass=float((a*match).sum(-1).mean()))
    return r


def score(root,arm,model,i,j):
    setup(i)
    base=arm=="original"
    home=root/("v2parcel"+model.lower()+str(i)) if base else name(root,arm,model,i,j)
    out=name(root,arm,model,i,j)
    if base:
        out.mkdir()
    cfg=load(home/"settings.json")
    p=home/"u2400.pt"
    check=load(home/("score.json" if base else "training.json"))["model"]
    assert stamp(p)==check
    packet=torch.load(p,map_location="cpu",weights_only=True)
    assert packet["through"]==2400 and packet["config"]==cfg
    m=(Routed if arm=="tied" else Parcel)(model)
    m.load_state_dict(packet["net"])
    m.eval()
    records=[]
    now=time.perf_counter()
    for new in (False,True):
        for kind in w.SETS:
            row=inspect(m,*w.token_deck(cases(kind,new)))
            records.append(dict(new=int(new),kind=kind,**row))
        if not new and base:
            first=load(home/"score.json")["panels"]
            assert all(r["prediction"]==z["clean"]["prediction"] for r,z in zip(records,first))
    x,y=copies()
    with torch.no_grad():
        n=int((m(x).argmax(-1)==y).all(-1).sum())
    write(out/"results.json",dict(arm=arm,form=model,seed=i,deck=j,checkpoint=check,records=records,
                                  copied=n,params=cfg["params"],seconds=time.perf_counter()-now))
    print(arm,model,i,j,n,[r["complete"] for r in records],flush=True)


def list_runs():
    for i in (1,2,3):
        for model in ("PD4","GP4"):
            yield "original",model,i,i
            yield "tied",model,i,i
    for i in (1,2,3):
        for j in (1,2,3):
            if i!=j:
                yield "cross","PD4",i,j


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("action",choices=("train","score"))
    p.add_argument("--wait",type=int,default=0)
    a=p.parse_args()
    if a.action=="train":
        for arm,cell,i,j in list_runs():
            if arm=="original":
                continue
            check_temperature()
            torch.cuda.empty_cache()
            with torch.cuda.stream(torch.cuda.Stream()):
                fit(a.root,arm,cell,i,j)
            torch.cuda.synchronize()
    else:
        end=time.monotonic()+a.wait
        while True:
            left=0
            for row in list_runs():
                home=name(a.root,*row)
                if (home/"results.json").exists():
                    continue
                if row[0]=="original" or (home/"training.json").is_file():
                    score(a.root,*row)
                else:
                    left+=1
            if not left or time.monotonic()>end:
                break
            time.sleep(15)
