"""Target-centred starting positions for testing proximity and release.

Positions are known only to the simulator. Moving them creates a controlled
distribution shift. A fresh independent episode starts at every radius.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

import action_eval as ae
import assembly
import checkpoint as ck
from evaluate import tally
import linger
import surface as s


ORIGIN=8850041
RADII=(1.20,1.33,1.48,1.52,1.80)


def build(device,origin):
    groups=[(s.SINGLE,s.NORMAL),(s.DOUBLE,s.NORMAL),(s.DRAG,s.NORMAL),(s.DRAG,s.ABORT)]
    task=s.make(origin,groups*32,device,"dev")
    rng=np.random.default_rng(origin+2521)
    angle=rng.uniform(0.,2.*np.pi,len(task.role))
    vector=np.stack((np.cos(angle),np.sin(angle)),axis=1)
    direction=torch.as_tensor(vector,device=device,dtype=task.screen.start.dtype)
    return task,direction


def offset(task,direction,radius):
    cursor=task.screen.target[:,0]+direction*radius
    env=task.screen._replace(start=cursor,appear=task.screen.appear*0)
    assert bool(((cursor>1.)&(cursor<126.)).all())
    return task._replace(screen=env)


@torch.no_grad()
def examine(net,folder,origin,device):
    task,unit=build(device,origin)
    loop=linger.Loop(net,task)
    records=[]
    for r in RADII:
        trial=offset(task,unit,r)
        state=s.start(net,trial)
        trace=loop.run(trial,state,128)
        rows=ae.analyse(trial,trace,0)
        report=dict(radius=r,total=tally([x["ok"] for x in rows]),n=len(rows),
             early=sum(x["early"] for x in rows),stuck=sum(x["held_after"] for x in rows),
             wrong=sum(x["wrong"] for x in rows),applied=sum(x["wrong_applied"] for x in rows),
             moved=int((trace.speed.amax(1)>.01).sum()),no_press=sum(not x["down"] for x in rows),
             **{k:tally([x["ok"] for x in rows if x["group"]==k]) for k in
                   ("single","double","drag","interrupted")})
        print(r,report["total"]["ok"],report["early"],report["stuck"],report["wrong"],flush=True)
        records.append(dict(summary=report,rows=rows))
    ck.record(folder/"near.json",dict(seed=net.core.seed,origin=origin,angles=unit.tolist(),
              targets=task.screen.target.tolist(),cases=records))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--origin",type=int,default=ORIGIN)
    cli.add_argument("--device",default="cuda")
    a=cli.parse_args()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    net,d=assembly.load(a.checkpoint,a.device)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,device=a.device,origin=a.origin,
           checkpoint=a.checkpoint,sources=ck.source(),os_input=False,usd=0))
    examine(net,folder,a.origin,a.device)
