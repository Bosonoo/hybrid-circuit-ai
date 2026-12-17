"""Continuous pointer development. Each stream lives for 1,500 ticks."""
from pathlib import Path
import sys
import os
import argparse
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
import numpy as np

import checkpoint as ck
import contract as io
from companion import Circuit
import runtime
from evaluate import motion,mean,median,summary,score,tally,fingerprint
import world


def make_segment(theme,j,offset=0):
    count=200
    groups=[]
    for group in range(4):
        code=world.COLD if j==0 else world.LATER
        # For a given window the position and size are independent of
        # the controller. No changes in response to that controller.
        groups.append(world.make(660113+12000*theme+10*j+group+offset,
                [code]*50,"cpu","dev",theme,group==j%4))
    return world.Scenes(*(torch.cat(items) for items in zip(*groups,strict=True)))


def transfer(item,device):
    return world.Scenes(*(x.to(device) for x in item))


def sub(item,a,b):
    return world.Scenes(*(x[a:b] for x in item))


def quality(rows):
    metrics=[r["motion"] for r in rows if r.get("motion")]
    bins={}
    for width in (5,7,9):
        for l,h in ((0,40),(40,80),(80,120),(120,200)):
            chunk=[r for r in rows if int(r["width"])==width and l<=r["distance"]<h]
            hits=[r for r in chunk if r["hit"]]
            bins[f"{width}_{l}_{h}"]=dict(n=len(chunk),hit=len(hits),
                 median_ms=median([20*r["arrival"] for r in hits]))
    return dict(n=len(metrics),bell=mean([r["bell"] for r in metrics]),
                leap=mean([r["leap"] for r in metrics]),
                mean_jerk=mean([r["jerk"] for r in metrics]),
                median_jerk=median([r["jerk"] for r in metrics]),
                secondary=mean([r["secondary"] for r in metrics]),
                overshoot=mean([r["overshoot"] for r in rows]),
                bins=bins)


@torch.no_grad()
def continuous(net,device,theme,mode,dst,offset=0):
    rows=[]
    t=time.perf_counter()
    sequences=[make_segment(theme,j,offset) for j in range(12)]
    ids=[fingerprint(x) for x in sequences]
    # Keep laboratory batch size constant. Every lane persists across
    # twelve changes of screen even in the presence of a missed reach.
    b=50
    runner=runtime.Runner(net,transfer(sub(sequences[0],0,b),device),mode)
    for start in range(0,200,b):
        ctx=None
        for j,group in enumerate(sequences):
            scene=transfer(sub(group,start,start+b),device)
            if ctx is None:
                ctx=runtime.first(net,scene)
            else:
                scene=scene._replace(start=ctx.body.cursor)
                ctx=runtime.Context(ctx.live,ctx.body,world.begin(ctx.body),torch.zeros_like(ctx.tick))
            runner.setup(scene,ctx)
            trace=runner.collect(125,False)
            ctx=io.detach(runner.ctx,True)
            table=score(scene,trace)
            for index,row in enumerate(table):
                row.update(lane=start+index,segment=j)
                begin=row["at"]
                row["first_quiet_step"]=int(bool(trace.move[index,0])) if begin else None
                row["after_first"]=int(trace.move[index,1:begin].sum()) if begin else None
                if begin:
                    row["drift"]=float((trace.cursor[index,:begin]-scene.start[index]).norm(dim=-1).max())
            rows.extend(table)
    assert len(rows)==2400
    tab=summary(rows)
    q=[r for r in rows if r["segment"]>0]
    tab["after_first"]=tally([not r["after_first"] for r in q])
    tab["max_quiet_drift"]=max(r["drift"] for r in q)
    tab["rotated_count"]=len(set((r["lane"],r["segment"]) for r in rows))
    tab["quality"]=quality(rows)
    limits={f"{c}_{k}":p for c,p in [("ordinary",95.),("faint",85.)] for k in ("cold","later")}
    tab["pointer"]=bool(all(tab[k]["pct"]>=v for k,v in limits.items()) and
        tab["median_hold"]<=1. and tab["quiet"]["pct"]>=99. and not tab["raw_device"])
    tab["movement"]=bool(tab["movement"] and tab["motion_n"]>=500)
    result=dict(theme=theme,mode=mode,elapsed=time.perf_counter()-t,
                decks=ids,summary=tab,rows=rows)
    ck.record(dst,result)
    print(dst.name,*(tab[k]["pct"] for k in limits),
        "quiet",tab["quiet"]["pct"],"hold",tab["median_hold"],
        "bell",tab["bell"],"leap",tab["leap"],"secs",result["elapsed"],flush=True)
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--modes",nargs="+",choices=("learned","fixed","offset","noise","teacher","cut","ideal"),
                     default=["learned","fixed","offset"])
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--alternate",action="store_true")
    args=cli.parse_args()
    d=ck.read(args.checkpoint)
    ck.initialise(d["config"]["seed"])
    model=Circuit(d["config"]["seed"])
    model.load_state_dict(d["model"])
    model.core.refresh()
    model.to(args.device).eval()
    out=ck.private(args.name)
    out.mkdir(parents=True,exist_ok=False)
    ck.record(out/"setup.json",dict(seed=d["config"]["seed"],sources=ck.source(),
        checkpoint=ck.reference(ck.locate(args.checkpoint)),alternate=args.alternate))
    digest={}
    for mode in args.modes:
        digest[mode]=[]
        for theme in (0,1):
            result=continuous(model,args.device,theme,mode,out/f"{mode}_{theme}.json",
                              150000 if args.alternate else 0)
            digest[mode].append(result["summary"])
    ck.record(out/"digest.json",digest)


if __name__=="__main__":
    main()
