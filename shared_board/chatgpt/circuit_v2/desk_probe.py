"""Practice-only diagnostics. No derived target is available to the scored tick."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from desk import Desk,compare
from draft import contacts
from fit_content import events,representation
from fit_desk import windows
import mini_windows as w
from paper_window import Pad
from trainer import now
from weave import replay
from visit_full import fp


def gates(net,pad):
    pairs=w.shapes.pairs("seen")
    target=[" ".join(w.shapes.NAMES[i] for i in p) for p in pairs]
    ideal=representation(net,events(net,pad,target))
    items=[]
    for j,f in enumerate(w.PRACTICE+w.DENY):
        x=[w.shapes.phrase(f,p) for p in pairs]
        estimates=net.habit(contacts(replay(net,pad,x)))
        actual=representation(net,events(net,pad,x))
        gap=(actual-ideal).abs().amax(1)
        items.append(dict(index=j,allowed=j<len(w.PRACTICE),n=len(x),
                scope=[float(t) for t in (estimates[:,0].amin(),estimates[:,0].amax())],
                activation=[float(t) for t in (estimates[:,1].amin(),estimates[:,1].amax())],
                memory_diff=float(gap.max()),matching=int((gap<1.e-5).sum())))
    return items


def spot(net):
    views,desk,_=windows(net.core.seed)
    results=[]
    for j in range(2):
        n=len(views)
        place=desk.locations[:,j][desk.identity[:,j]==0]
        grid=torch.arange(128)
        xx=grid[None]-place[:,0,None]
        yy=grid[None]-place[:,1,None]
        distance=torch.maximum(xx.abs()[:,None,:],yy.abs()[:,:,None])
        wanted=distance<=2
        for dx,dy in ((None,None),(0,0),(-2,1),(2,-1)):
            image=views[:,j].clone()
            if dx is not None:
                mask=((xx-dx).abs()<=1)[:,None,:]&((yy-dy).abs()<=1)[:,:,None]
                image=torch.where(mask[:,None],.98,image)
            power=torch.cat([compare(image[i:i+8],net.filters)[:,j] for i in range(0,n,8)])
            outside=power.masked_fill(wanted,0.)
            far=power.masked_fill(distance<=12,0.)
            rows=dict(role=j,n=n,dx=dx,dy=dy,spill=int((outside.amax((1,2))>.01).sum()),
                      competitor=int((far.amax((1,2))>.05).sum()),
                      seen=int((power[torch.arange(n),place[:,1],place[:,0]]>.8).sum()),
                      peak_far=float(far.amax()))
            results.append(rows)
    return results


@torch.no_grad()
def main(a):
    net,_=assembly.load(a.checkpoint,"cpu")
    assert isinstance(net,Desk)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    z=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),at=now(),
           privileged=True,os_input=False,usd=0,language=gates(net,Pad("cpu")),appearance=spot(net))
    ck.record(folder/"window_probe.json",z)
    print([(round(r["activation"][0],3),r["matching"]) for r in z["language"]],
          [(r["seen"],r["competitor"]) for r in z["appearance"]],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--name",required=True)
    main(parser.parse_args())
