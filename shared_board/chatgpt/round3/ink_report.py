"""Reconstruct every geometry grade from the moves and the public generator."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ink_world import DECK,HORIZON,STEPS,SIDE,KINDS,SALTS,held,TOUCH,STOP
from ink_fit import OUT,CODE,UPDATES,BATCH


def replay(actions,world,mode):
    n=len(world.start)
    assert len(actions)==n and all(len(s)==HORIZON and s.isdecimal() for s in actions)
    tape=np.array([list(map(int,s)) for s in actions],dtype=int)
    assert (tape<=STOP).all()
    q=np.arange(n)
    loc=world.start.numpy().copy()
    step=np.array(STEPS+((0,0),(0,0)))
    mark=np.zeros((n,SIDE,SIDE),dtype=np.float32)
    down=np.zeros(n,dtype=bool)
    start=np.full((n,2),-100)
    touch=np.zeros(n,dtype=int)
    moving=np.ones(n,dtype=bool)
    length=np.zeros(n,dtype=int)
    counts=np.zeros(n,dtype=int)
    jumps=np.zeros(n,dtype=int)
    walk=[]
    for command in tape.T:
        assert (command[~moving]==STOP).all()
        if mode=="slip":
            event=(touch==world.lengths.numpy()//2)&down
            loc=(loc+world.slips.numpy()*event[:,None]).clip(0,SIDE-1)
            jumps+=event
        counts+=moving
        moving &= command!=STOP
        loc=(loc+step[command]).clip(0,SIDE-1)
        new=(command==TOUCH)&~down
        start[new]=loc[new]
        down=(down | new)&moving
        mark[q[down],loc[down,1],loc[down,0]]=1.
        touch+=down
        walk.append(np.where(down[:,None],loc,-10))
        length+=(command<TOUCH)&down
    assert (jumps<=1).all()
    first=((start-world.paths[:,0].numpy())**2).sum(-1)<=1
    hits=dict(touch=touch>0,start=first,finished=(touch>0)&~moving,untouched=touch==0,
              exact_end=~moving,slipped=jumps>0)
    return hits,torch.from_numpy(mark),np.stack(walk,1),counts,length


def close_to(x,r):
    a=torch.arange(-r,r+1)
    disk=(a[:,None].square()+a.square()<=r*r).float()
    return F.conv2d(x[:,None],disk[None,None],padding=r)[:,0].gt(0)


def geometry(hits,mark,truth):
    hit={**hits}
    hit["exact"]=(mark==truth).flatten(1).all(-1).numpy()
    for r in [1,3]:
        recall=(truth*close_to(mark,r)).sum((1,2))/truth.sum((1,2)).clamp_min(1)
        stray=(mark*~close_to(truth,r)).sum((1,2))/mark.sum((1,2)).clamp_min(1)
        hit["coverage"+str(r)]=recall.numpy()
        hit["stray"+str(r)]=stray.numpy()
        hit["success"+str(r)]=(hits["start"] & hits["finished"] & (recall.numpy()>=.90)
                              & (stray.numpy()<=.10))
    return hit


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def grade(films,deck):
    cases={}
    for label,(key,w) in deck.items():
        mode=label.split("_")[1]
        film=films[label]
        assert film["proof"]==key
        hits,mark,_,ticks,length=replay(film["actions"],w,mode)
        hit=geometry(hits,mark,w.truth)
        if mode=="exchange":
            hit["donor"]=geometry(hits,mark,w.truth.roll(DECK//2,0))["success1"]
        cases[label]=(hit,ticks,length)
    return cases


def report(code=CODE,updates=UPDATES,source=held,panels=KINDS,salts=SALTS):
    torch.set_num_threads(1)
    folder=OUT/code
    deck={}
    for salt in salts:
        for mode in panels:
            w=source(salt,mode)
            for val in (("open","exchange","forget") if mode=="open" else (mode,)):
                deck[f"{salt}_{val}"]=(w.key(),w)
    rows=[]
    sensitivity=[]
    read=lambda tag,part:json.loads((folder/(tag+"_"+part+".json")).read_text())
    for seed in range(1,4):
        pair=[read(f+"PE"+str(seed),"fit") for f in "CG"]
        assert all(pair[0][key]==pair[1][key] for key in ("practice","records","updates","batch"))
        assert abs(pair[0]["parameters"]/pair[1]["parameters"]-1)<.01
        for family,training in zip("CG",pair,strict=True):
            tag=family+"PE"+str(seed)
            outcome=read(tag,"test")
            assert tag==training["tag"]==outcome["tag"]
            assert training["model"]==outcome["checksum"]!=training["initial"]
            assert training["updates"]==updates and training["batch"]==BATCH
            assert sum(v["frames"] for v in training["curve"])==updates*BATCH
            assert deck.keys()==outcome["panels"].keys()
            all_cases=grade(outcome["panels"],deck)
            for label,(values,ticks,length) in all_cases.items():
                salt,mode=label.split("_")
                d=dict(model=family,seed=seed,salt=int(salt),style=mode)
                basic=all_cases[salt+"_open"][0]["success1"]
                if mode in ("exchange","forget"):
                    values["loss"]=basic*1.-values["success1"]
                mean={k:float(100*np.mean(v)) for k,v in values.items()}
                criteria=dict(start=90,finished=90,coverage1=90,stray1=-10,success1=80,success3=80)
                if mode=="exchange":
                    criteria=dict(donor=80,loss=40)
                elif mode=="forget":
                    criteria=dict(loss=20)
                elif mode=="blank":
                    criteria=dict(untouched=99)
                failed=[k for k,gate in criteria.items() if
                        (mean[k]>-gate if gate<0 else mean[k]<gate)]
                rows.append(dict(**d,**{k:round(v,6) for k,v in mean.items() if k not in ("loss","donor")},
                                 donor=mean.get("donor",""),loss=mean.get("loss",""),ticks=ticks.mean(),
                                 drawn=length.mean(),passed=int(not failed),failed="|".join(failed)))
                # Open arms are paired by origin. Other episodes are independent.
                paired=mode in ("open","exchange","forget","slip","style")
                n=DECK//2 if paired else DECK
                r=np.random.default_rng(int(salt)+51631)
                w=r.multinomial(n,np.full(n,1/n),size=2500)
                for key,v in values.items():
                    low,high=np.percentile((w @ v.reshape(-1,n).mean(0))*100/n,[2.5,97.5])
                    sensitivity.append(dict(**d,key=key,rate=mean[key],low=low,high=high))
            z=[(r["style"],r["success1"]) for r in rows[-len(deck):] if r["salt"]==salts[1]]
            print(tag,z)
    write(folder/"per_panel.csv",rows)
    write(folder/"intervals.csv",sensitivity)


if __name__=="__main__":
    report()
