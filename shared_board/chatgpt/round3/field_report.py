"""R3FIELD. Rebuild the physical trajectory from public films only."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from field_world import (SIDE,N,STEPS,LIMIT,SALTS,PANELS,ALPHABET,TOUCH,LIFT,DONE,make)
from field_fit import TAGS,OUT,CODE,BATCH,UPDATES
from ink_report import close_to


def csv_rows(path,rows):
    import csv
    with path.open("w",encoding="utf8",newline="") as f:
        labels=list(dict.fromkeys(k for row in rows for k in row))
        table=csv.DictWriter(f,fieldnames=labels,lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def replay(films,deck):
    n=len(deck.pen)
    assert len(films)==n and all(len(s)==LIMIT and set(s)<=set(ALPHABET) for s in films)
    tape=np.array([[ALPHABET.index(c) for c in s] for s in films])
    moves=np.array(STEPS+((0,0),)*3)
    pos=deck.pen.numpy().copy()
    down=np.zeros(n,dtype=bool)
    wet=np.zeros((n,SIDE,SIDE),dtype=np.float32)
    fell=np.zeros_like(wet)
    released=np.zeros_like(wet)
    counts=np.zeros(n,dtype=int)
    steps=np.zeros(n,dtype=int)
    waiting=np.ones(n,dtype=bool)
    loops=np.zeros_like(wet)
    identical=np.zeros_like(wet)
    first=pos.copy()
    for command in tape.T:
        press=command==TOUCH
        stop=command==LIFT
        done=command==DONE
        assert done[~waiting].all()
        assert not (press&down).any() and not (stop&~down).any() and not (done&down).any()
        steps+=waiting
        waiting &= ~done
        pos=(pos+moves[command]).clip(0,SIDE-1)
        x,y=pos.T
        first[press]=pos[press]
        counts+=press
        fell[press,y[press],x[press]]+=1
        released[stop,y[stop],x[stop]]+=1
        distance=np.abs(pos-first).max(-1)
        near=stop&(distance<=1)
        same=stop&(distance==0)
        loops[near,first[near,1],first[near,0]]+=1
        identical[same,first[same,1],first[same,0]]+=1
        down=(down|press)&~stop
        wet[down,y[down],x[down]]=1.
    results=(wet,fell,released,loops,identical,counts,~waiting,steps)
    return tuple(torch.from_numpy(x) for x in results)


def measure(draw,deck,shift=False):
    wet,start,lift,loop,identical,count,done,ticks=draw
    n=len(count)
    truth=deck.components.float()
    expect=deck.count
    closed=deck.loop
    if shift:
        truth,expect,closed=[v.roll(n//2,0) for v in (truth,expect,closed)]
    picture=truth.amax(1)
    empty=expect==0
    # All components are disjoint and separated by more than two pixels.
    # Require one physical press in each one-pixel halo with no extras.
    masks=close_to(truth.flatten(0,1),1).reshape_as(truth)
    assert masks.sum(1).max()<=1
    needed=truth.flatten(2).any(-1)
    seen=close_to(wet,1)
    areas=truth.flatten(2).sum(-1).clamp_min(1)
    hit=(truth*seen[:,None]).flatten(2).sum(-1)/areas
    per=(mask_hits(start,masks)==needed.long()).all(-1)
    per=per & ((hit>=.9)|~needed).all(-1)
    def gaps(found):
        return ((mask_hits(found,masks)>0)|~closed).all(-1)
    coverage=(picture*seen).flatten(1).sum(-1)/picture.flatten(1).sum(-1).clamp_min(1)
    stray=(wet*~masks.any(1)).flatten(1).sum(-1)/wet.flatten(1).sum(-1).clamp_min(1)
    marks=wet.eq(picture).flatten(1).all(-1)
    okay=done & (coverage>=.90) & (stray<=.10) & ~empty
    once=okay & per & count.eq(expect)
    return dict(finished=done,coverage=coverage,stray=stray,success=okay,components=once,
                closed_near=once&gaps(loop),closed_equal=once&gaps(identical),
                exact=marks,clean=marks&once,untouched=count.eq(0),
                started=count.gt(0),extra=count.gt(expect),timeout=~done)


def mask_hits(x,mask):
    return (x[:,None]*mask).flatten(2).sum(-1)


def validate(folder,steps):
    for seed in (1,2,3):
        pair=[]
        for f in "CG":
            name=f+"PE"+str(seed)
            a=json.loads((folder/(name+"_fit.json")).read_text())
            assert a["tag"]==name and a["seed"]==seed and a["batch"]==BATCH
            assert a["updates"]==steps==sum(z["updates"] for z in a["curve"])
            assert a["model"]!=a["initial"]
            pair.append(a)
        assert pair[0]["practice"]==pair[1]["practice"]
        assert abs(pair[0]["parameters"]/pair[1]["parameters"]-1)<.01


def report(code=CODE,salts=SALTS,panels=PANELS,source=make,steps=UPDATES):
    torch.set_num_threads(1)
    root=OUT/code
    validate(root,steps)
    rows=[]
    ranges=[]
    decks={}
    for salt in salts:
        for kind in panels:
            d=source(salt,kind)
            for x in (("mixed","exchange","erase","pool") if kind=="mixed" else (kind,)):
                decks[f"{salt}_{x}"]=d
    for tag in TAGS:
        m=json.loads((root/(tag+"_fit.json")).read_text())
        doc=json.loads((root/(tag+"_test.json")).read_text())
        assert doc["tag"]==tag and doc["checksum"]==m["model"]
        assert decks.keys()==doc["panels"].keys()
        normal={}
        for label,deck in decks.items():
            data=doc["panels"][label]
            assert data["proof"]==deck.evidence()
            salt,kind=label.split("_")
            world=replay(data["actions"],deck)
            scores=measure(world,deck)
            if kind=="mixed":
                normal[salt]=scores["success"].float()
            n=len(deck.pen)//2
            scores["paired"]=scores["success"].reshape(2,n).all(0).repeat(2)
            if kind in ("exchange","erase","pool"):
                scores["loss"]=normal[salt]-scores["success"].float()
            if kind=="exchange":
                donor=measure(world,deck,True)
                scores["donor"]=donor["success"]
                scores["both_donors"]=donor["success"].reshape(2,n).all(0).repeat(2)
            limits=dict(finished=95,coverage=90,stray=-10,success=85,components=80)
            if kind=="exchange":
                limits=dict(donor=80,loss=40)
            if kind=="erase":
                limits=dict(loss=40)
            if kind=="pool":
                limits={}
            if kind=="empty":
                limits=dict(untouched=90)
            meta=dict(model=tag[0],seed=int(tag[-1]),salt=int(salt),style=kind)
            values={}
            gen=np.random.default_rng(73537+int(salt))
            sample=gen.multinomial(n,np.full(n,1/n),size=2000)
            for k,v in scores.items():
                view=v.double().numpy().reshape(2,n).mean(0)
                pct=100.*view.mean()
                values[k]=pct
                lo,hi=np.percentile((sample @ view)*100/n,[2.5,97.5])
                ranges.append(dict(**meta,key=k,percent=pct,low=lo,high=hi))
            failed=[k for k,v in limits.items() if (values[k]<v if v>=0 else values[k]>-v)]
            rows.append(dict(**meta,**values,touches=float(world[5].float().mean()),
                        steps=float(world[7].float().mean()),failed="|".join(failed),passed=int(not failed)))
        print(tag,[(q["style"],round(q["success"],1),round(q["components"],1))
                   for q in rows[-len(decks):] if q["salt"]==salts[-1]],flush=True)
    csv_rows(root/"per_panel.csv",rows)
    csv_rows(root/"intervals.csv",ranges)


if __name__=="__main__":
    report()
