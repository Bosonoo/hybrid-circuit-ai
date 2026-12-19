"""Fixed sensor comparison. The evaluation deliberately supplies the ideal colour."""
import argparse
import json
import math
import numpy as np
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F

import atlas_test as atlas
from alias_run import proof
import checkpoint as ck
import gamut_world as paint
import mini_windows as app
from paperlight import isolated
import pause_world as world
from ribbon_optics import vertical
from trainer import now
from well import neighbours


METHODS=("plain","suppress","vertical")
ORIGINS=(23500777,23550799)
MODES=("single","missing","duplicate")


def measurements(image,want):
    error=(image-want[:,:,None,None]).square().sum(1).sqrt()
    power=((.10-error)/.06).clamp(0.,1.)
    cursor=image.new_full((len(image),2),96.)
    for tag,x in zip(METHODS,(power,isolated(power),vertical(image,power)),strict=True):
        field=F.pad(x[:,:16,10:74],(10,54,0,112))
        a=neighbours(field,cursor)
        mass=F.avg_pool2d(a[:,None,:24],7,stride=1,padding=3)[:,0]*49.
        remaining=mass
        peaks=[]
        grid_x=torch.arange(128,device=a.device)
        grid_y=torch.arange(24,device=a.device)
        for _ in range(3):
            best,index=remaining.flatten(1).max(1)
            x,y=index%128,index//128
            peaks.append(torch.stack((x,y,best),1))
            dx=(x[:,None]-grid_x).abs()<=6
            dy=(y[:,None]-grid_y).abs()<=6
            remaining=remaining.masked_fill(dy[:,:,None]&dx[:,None,:],0.)
        yield tag,torch.stack(peaks,1).tolist()


def score(peaks,occupied):
    active=[(x,y) for x,y,level in peaks if level>=12.]
    found=sum(any(math.hypot(x-u,y-v)<=1.5 for x,y in active) for u,v in occupied)
    count=len(active)
    exact=found==len(occupied)==count
    safe=exact or (len(occupied)==2 and not count)
    return dict(count=count,found=found,exact=exact,safe=safe)


def fresh(origin,n):
    rng=np.random.default_rng(origin)
    names=np.arange(n)%10
    rng.shuffle(names)
    layouts=[]
    for i in names:
        deck=rng.choice(np.delete(np.arange(10),i),3,replace=False)
        slots=rng.permutation([int(i),*deck])
        layouts.append(dict(alt=int(i),mix=slots.tolist()))
    return layouts


def layouts(seed):
    for index in range(13):
        origin,_,_,group=atlas.setup(index)
        yield "atlas",origin,group
    for fixed in ORIGINS:
        origin=fixed+1009*seed
        yield "fresh",origin,fresh(origin,256)


def frames(board,group,style,condition):
    # Teacher code only. Never exposed to the contact.
    xy=board.ribbon.long()
    scene=board.frames[:,app.SHEET].clone()
    requested=[g["alt"] for g in group]
    nominal=torch.from_numpy(paint.SWATCH[requested])
    cases=[]
    for i,r in enumerate(group):
        target=r["mix"].index(r["alt"])
        x,y=xy[i,target].tolist()
        u,v=xy[i,(target+1)%4].tolist()
        if style!="ordinary":
            assert r["alt"] in (8,9)
            scene[i]=nominal[i,:,None,None]
            for k,(a,b) in enumerate(xy[i].tolist()):
                scene[i,:,b-3:b+4,a-3:a+4]=board.paint[i,k,:,None,None]
            if style=="exact":
                scene[i,:,y-3:y+4,x-3:x+4]=nominal[i,:,None,None]
        background=scene[i,:,1,76].clone()
        swatch=scene[i,:,y,x].clone()
        invisible=bool((swatch==background).all())
        if condition=="missing":
            scene[i,:,y-3:y+4,x-3:x+4]=background[:,None,None]
            occupied=[]
        elif condition=="duplicate":
            scene[i,:,v-3:v+4,u-3:u+4]=swatch[:,None,None]
            occupied=[(x,y),(u,v)]
        else:
            occupied=[(x,y)]
        cases.append(dict(i=i,target=r["alt"],where=occupied,hidden=invisible,
                     background=background.tolist(),sample=swatch.tolist()))
    return scene,nominal,cases


def panel(source,origin,group):
    board=world.desktop(group,origin,"cpu")
    for style in (("ordinary",) if source=="atlas" else ("ordinary","same","exact")):
        if style=="ordinary":
            subset=group
            part=board
        else:
            ids=[i for i,r in enumerate(group) if r["alt"] in (8,9)]
            subset=[group[i] for i in ids]
            part=type(board)(*(a[ids] for a in board))
        empty=None
        for condition in MODES:
            img,want,cases=frames(part,subset,style,condition)
            fingerprint=proof(img)
            if style=="exact":
                if condition=="single":
                    empty=fingerprint
                elif condition=="missing":
                    assert empty==fingerprint
            for key,values in measurements(img.float()/255.,want.float()/255.):
                for c,peaks in zip(cases,values,strict=True):
                    yield dict(**c,origin=origin,style=style,case=condition,sensor=key,source=source,
                        fingerprint=fingerprint,peaks=peaks,**score(peaks,c["where"]))


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    settings=dict(seed=a.seed,source="ideal requested spectra",visual=True,os_input=False,usd=0.,
                  updates=0,device="cpu",threshold=12.,radius=1.5)
    ck.record(dest/"settings.json",dict(at=now(),**settings,sources=ck.source()))
    start=time.perf_counter()
    records=[]
    for source,origin,group in layouts(a.seed):
        # The deterministic 104 natural displays do not vary across fits.
        if source=="atlas" and a.seed!=3:
            continue
        rows=list(panel(source,origin,group))
        records.extend(rows)
    duration=time.perf_counter()-start
    ck.record(dest/"ribbon.json",dict(**settings,rows=records,seconds=duration))
    print(a.seed,len(records),round(duration,1),[sum(not r["safe"] for r in records if r["sensor"]==m
          and r["style"]!="exact") for m in METHODS])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    run(p.parse_args())
