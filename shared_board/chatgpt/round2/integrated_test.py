"""Repeat earned skills with the same one-file candidate for every task."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from companion import Spoken,Session,load
from lessons import WORK,load_json,save_json
from train import clock,setup
from scenes import scene,mask,SINGLE
from joint import clip_speed
from pen_test import earlier
from refer_test import test
from eye_test import evaluate
from sequence import uninterrupted
from v10_world import referee
import world


@torch.inference_mode()
def point(name,c,d,p,device,prefix="I1",loader=load,system=Session):
    net,meta = loader(name,c,device,prefix)
    agent = system(net,c)
    seed = int(name[1])
    row = dict(started=clock(),name=name,meta=meta,stage="retention")
    row["earlier"] = earlier(agent,seed,d,p,{})
    rng = np.random.default_rng(810151+seed)
    n = world.N
    sc = scene(rng,n,True)
    want = rng.integers(3,size=n)
    start = torch.as_tensor(sc.start,device=device)
    goal = torch.as_tensor(sc.goals(want),device=device)
    for label,num in (("strict",1),("blank",0)):
        rgb = sc.raster(mask(want,np.full(n,num)),device)
        turn,eye = agent.observe([SINGLE[0]]*n,frame=rgb)
        agent.generate(turn)
        pos,st = start,turn.state
        dis,moves,contact = [],[],[]
        for _ in range(120):
            m,v,z,st = net.event(st,pos,eye,agent.motor_fixed,agent.visual)
            pos = (pos+(m>0)[:,None]*clip_speed(v)).clamp(0.,127.)
            dis.append((pos-goal).norm(dim=-1))
            moves.append(m>0)
            contact.append(z>0)
        error,go,pressed = [torch.stack(seq,1) for seq in (dis,moves,contact)]
        baseline = world.grade(error,go)[0]
        if num==1:
            assert baseline["hit"]==row["earlier"]["single"]["hit"]
        row[label] = dict(n=n,touch=int((error[:,:100]<=1.).any(1).sum()),
                          within_one=int((error[:,-10:]<=1.).all(1).sum()),up=int((~pressed.any(1)).sum()),
                          quiet=int((~go.any(1)).sum()))
    row["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_retention_result.json",row)
    print(clock(),name,"pointing recorded",flush=True)


def run(names,stage,device,prefix="I1",loader=load,system=Session,bench_seed=7,probe_seed=88171,
        seq_seed=41509,salt=31322,options=None):
    setup(device)
    d,p = [load_json(WORK/f"{n}.json") for n in ("practice","panels")]
    c = Spoken(d)
    modes = dict(all=["sessions","pictures","retention","follow"],cpu=["language","memory"],
                 vision=["sequence","eye"])
    stages = modes.get(stage,[stage])
    vd = referee() if any(k in stages for k in ("sequence","eye")) else None
    for name in names:
        for k in stages:
            if k=="retention":
                point(name,c,d,p,device,prefix,loader,system)
            elif k=="eye":
                evaluate(vd,name,c,device,prefix,loader,system,bench_seed,probe_seed)
            elif k=="sequence":
                uninterrupted(vd,name,d,p,device,prefix,loader,system,salt,seq_seed)
            else:
                test(name,d,p,k,device,prefix,loader,system,**(options or {}))
                if k in ("follow","memory") and not options:
                    from revision_test import extended
                    extended(name,d,p,k,device,prefix,loader,system)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",default="all")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    run(args.runs,args.stage,args.device)
