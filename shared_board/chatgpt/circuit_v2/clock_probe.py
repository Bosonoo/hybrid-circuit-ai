"""Find which sampled junctions matter while the legacy channel is clocked.

The privileged operations in this file are causal interventions by an
examiner. They never write to a saved policy. Reference characters are
teacher forced. Passing requires a correct greedy distribution on each
symbol of every answer, including its ending newline, in that history.
"""
import argparse
import sys
from pathlib import Path
import itertools

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import checkpoint as ck
import contract as io
from companion import Circuit
from core import Charge
import world
from runtime import first
from interleave import transform
import release
import strobes
import json

CANDIDATES=("v2","v3","v4","vo","lread")


@torch.no_grad()
def run(net,seed,gap):
    old=release.legacy()
    ref=json.loads((release.HOME/"release.json").read_text())["fixtures"][seed-1]
    parts=[comb for n in range(len(CANDIDATES)+1) for comb in itertools.combinations(CANDIDATES,n)]
    masks={name:torch.tensor([name in p for p in parts])[:,None] for name in CANDIDATES}
    batch=len(parts)
    scene=transform(world.make(701101,[world.EMPTY],"cpu","dev"),lambda x:x.expand(batch,*x.shape[1:]))
    ctx=first(net,scene)
    live,body=ctx.live,ctx.body
    t=torch.zeros(batch,dtype=torch.long)
    motion=torch.zeros_like(t)
    strobe_motion=torch.zeros_like(t)
    all_ok=[]
    for q,a in zip(ref["questions"],ref["answers"]):
        qs=old.dw.encode("Q: "+q+"\nA: ")
        example=old.dw.encode("Q: "+q+"\nA: "+a+"\n")
        exact=torch.ones(batch,dtype=torch.bool)
        for j,k in enumerate(example):
            saved=live.charges
            for _ in range(gap):
                y,live=net(world.picture(scene,t,body),live)
                cmd=io.propose(y,body)
                body=io.apply(body,cmd)
                t+=1
                motion+=cmd.move
            q0=live.charges
            selected={name:torch.where(mask,getattr(saved,name),getattr(q0,name))
                      for name,mask in masks.items()}
            live=live._replace(charges=q0._replace(**selected))
            value=torch.full((batch,1),int(k))
            y,live,_=net.tick(world.picture(scene,t,body),live,value,torch.ones_like(value,dtype=torch.bool))
            cmd=io.propose(y,body)
            body=io.apply(body,cmd)
            motion+=cmd.move
            strobe_motion+=cmd.move
            t+=1
            if len(qs)<=j+1<len(example):
                exact&=y.text.argmax(-1)==int(example[j+1])
        all_ok.append(exact)
    rows=[]
    for i,p in enumerate(parts):
        rows.append(dict(saved=list(p),count=sum(getattr(live.charges,name).shape[1] for name in p),
            answers=[int(v[i]) for v in all_ok],exact=int(sum(v[i] for v in all_ok)),
            moved=int(motion[i]),active_moves=int(strobe_motion[i]),ticks=int(t[i])))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--gap",type=int,default=1)
    args=p.parse_args()
    d=ck.read(args.checkpoint)
    seed=d["config"]["seed"]
    ck.initialise(seed)
    net=Circuit(seed).eval()
    net.load_state_dict(d["model"])
    net.core.refresh()
    strobes.isolate(net)
    folder=ck.private(args.name)
    folder.mkdir(exist_ok=False)
    rows=run(net,seed,args.gap)
    ck.record(folder/"clock.json",dict(checkpoint=ck.reference(ck.locate(args.checkpoint)),gap=args.gap,rows=rows))
    print([(r["saved"],r["exact"],r["moved"]) for r in rows if len(r["saved"])<=1])
    print("Smallest complete",min((r for r in rows if r["exact"]==12),key=lambda r:r["count"],default=None))
