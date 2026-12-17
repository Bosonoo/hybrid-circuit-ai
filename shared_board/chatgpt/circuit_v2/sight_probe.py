"""Untrained evidence screen, never used as a score for a hand."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
import numpy as np

import checkpoint as ck
import world
import contract as io
from achromatic import RULES
from evaluate import tally


def y8(seed,theme,n):
    from y8 import bench_modules
    eye,dark=bench_modules()
    cls=dark.DarkWorld if theme else dark._World
    cases=[cls(np.random.default_rng([seed,35,b]),"PF") for b in range(n)]
    for w in cases:
        w._new_target()
    pos=np.stack([w.pos for w in cases])
    target=np.stack([w.centre() for w in cases])
    visible=np.stack([w.render() for w in cases])
    for w in cases:
        w.target=None
    hidden=np.stack([w.render() for w in cases])
    return (torch.tensor(np.concatenate((visible,hidden)))[:,None].expand(-1,3,-1,-1),
        torch.tensor(np.concatenate((pos,pos))).float(),torch.tensor(target).float())


def mixed(seed,theme,faint,n):
    scene=world.make(seed,[world.COLD]*n,"cpu","dev",theme,bool(faint),True)
    body=io.rest(scene.start)
    on=world.picture(scene,scene.kind,body)
    off=world.picture(scene,scene.kind-1,body)
    return torch.cat([on.pixels,off.pixels]),on.cursor.repeat(2,1),scene.target[:,0]


def score(light,centre,n):
    p=F.avg_pool2d(light,4)[:,0]
    grid=torch.arange(32)*4.+1.5
    norm=p.sum((-1,-2)).clamp_min(.0001)
    detected=p.amax((-1,-2))>.008
    x=(p.sum(1)@grid)/norm
    y=(p.sum(2)@grid)/norm
    position=torch.stack((x,y),-1)
    distance=(position[:n]-centre).norm(dim=-1)
    return dict(located=tally((detected[:n] & (distance<=1.5)).tolist()),
                quiet=tally((~detected[n:]).tolist()),seen=int(detected[:n].sum()),
                error=float(distance.median()))


@torch.no_grad()
def run(name,n,extra=0):
    ck.initialise(1)
    folder=ck.private(name)
    folder.mkdir(exist_ok=False)
    report=[]
    for theme in (0,1):
        for faint in (0,1,2):
            seed=720003+theme*3000+faint*500+extra
            image,cursor,centre=y8(seed,theme,n) if faint==2 else mixed(seed,theme,faint,n)
            for rule,transform in RULES.items():
                light=torch.cat([transform(x,p) for x,p in zip(image.split(32),cursor.split(32))])
                row=dict(rule=rule,theme=theme,kind=("ordinary","faint","Y8")[faint],seed=seed,
                         **score(light,centre,n))
                report.append(row)
                print(rule,theme,row["kind"],row["located"]["ok"],row["quiet"]["ok"],n,flush=True)
    ck.record(folder/"probe.json",dict(sources=ck.source(),n=n,rows=report))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--n",type=int,default=256)
    cli.add_argument("--extra",type=int,default=0)
    args=cli.parse_args()
    run(args.name,args.n,args.extra)
