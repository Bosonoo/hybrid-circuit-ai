"""Matched spatial offsets with no locations entering either search policy."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))

import hashlib
import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
import contract as io
from pane_field import WIDTH,HEIGHT,THRESHOLD,unit
from pane_sizes import Sized
import pane_world as w
from phase_field import compare
from read_reply import conversation
from trainer import now


ORIGIN=16431851
GROUPS=((16,"nearest",False),(20,"nearest",False),(24,"nearest",False),
        (20,"bilinear",False),(24,"bilinear",False),(20,"nearest",True),
        (20,"bicubic",False),(24,"bicubic",False))
N=16


def quartet(scene,target,i,k,duplicate):
    # The same frame, focal polarity, cursor and surroundings. In the
    # duplicate condition the competing pane also stays fixed.
    x,y=(target[i]//2*2).tolist()
    side=8*k
    x=min(x,(WIDTH//2 if x<WIDTH//2 else WIDTH)-side-2)
    y=min(y,HEIGHT-side-2)
    base=type(scene)(*(t[i:i+1].expand(4,*t.shape[1:]) for t in scene))
    positions=target.new_tensor([[x,y],[x+1,y],[x,y+1],[x+1,y+1]])
    address=w.compose(base.walls,positions,torch.ones_like(base.focus),side)
    return base._replace(address=address),positions


def native(image,position,side,marker):
    # Privileged check to distinguish missed search from an illegible
    # local aperture. It runs only after both policy paths have returned.
    r=F.interpolate(marker,size=(side,side),mode="nearest")
    views=torch.stack([frame[0,y:y+side,x+side:x+2*side]
                       for frame,(x,y) in zip(image,position.tolist(),strict=True)])
    return (unit(views)*unit(r[0])).sum((-2,-1)).abs()


def readout(chosen,true,k,duplicate):
    x,y,width,score,rival,found=chosen
    dx=x-true[0]
    dy=y-true[1]
    exact=bool(found and not dx and not dy and width==k)
    return dict(dx=dx,dy=dy,k=width,peak=score,rival=rival,found=bool(found),
                correct=not found if duplicate else exact)


def aggregate(rows):
    summary=dict(n=len(rows),matched=sum(x["native"]>=THRESHOLD for x in rows))
    for arm in ("old","near"):
        summary[arm]=sum(x[arm]["correct"] for x in rows)
        for parity,label in enumerate(("even","odd")):
            summary[arm+"_"+label]=sum(x[arm]["correct"] and x["y"]%2==parity for x in rows)
        summary[arm+"_quartets"]=sum(all(t[arm]["correct"] for t in rows[j:j+4])
                                       for j in range(0,len(rows),4))
    summary["lost"]=sum(x["old"]["correct"] and not x["near"]["correct"] for x in rows)
    summary["gained"]=sum(x["near"]["correct"] and not x["old"]["correct"] for x in rows)
    return summary


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net) is Sized
    seed=net.core.seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    setting=dict(at=now(),checkpoint=a.checkpoint,stage=d["config"]["stage"],seed=seed,n=N,
               origin=ORIGIN+seed,groups=GROUPS,device="cpu",sources=ck.source(),
               updates=0,usd=0,os_input=False)
    ck.record(folder/"settings.json",setting)
    overall=[]
    for j,(k,method,duplicate) in enumerate(GROUPS):
        salt=ORIGIN+seed+1009*j
        owner=w.Owner("cpu",method)
        page=owner.image(conversation(N)[0][0],salt)
        scene,target=w.board(page,salt,"duplicate" if duplicate else "single",8*k)
        body=io.rest(torch.tensor([[76.,124.]]).repeat(4,1))
        rows=[]
        h=hashlib.sha256()
        for i in range(N):
            base,truth=quartet(scene,target,i,k,duplicate)
            image=w.reveal(base.frame,base,body,method).clamp(0.,1.).mean(1,keepdim=True)
            h.update(image.numpy().tobytes())
            standard,compact=compare(image,net.marker)
            if i==0:
                assert ck.differences(net.locate(image),standard)==0.
            truth_scores=native(image,truth,k,net.marker)
            for n,pos in enumerate(truth.tolist()):
                rows.append(dict(quartet=i,x=pos[0],y=pos[1],native=float(truth_scores[n]),
                    old=readout(standard[n].tolist(),pos,k,duplicate),
                    near=readout(compact[n].tolist(),pos,k,duplicate)))
        s=aggregate(rows)
        meta=dict(index=j,origin=salt,seed=seed,k=k,method=method,duplicate=duplicate,
                  fingerprint=h.hexdigest(),**s)
        ck.record(folder/f"alignment_{j}.json",dict(**meta,rows=rows))
        print(k,method,duplicate,s,flush=True)
        overall.append(meta)
    ck.record(folder/"phase_study.json",dict(seed=seed,measures=overall))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
