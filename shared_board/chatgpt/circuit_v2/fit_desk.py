"""Training-only exposure of successful click patches and affordances."""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import assembly
import checkpoint as ck
import contract as io
from desk import Desk,rough,compare,responsive
import mini_windows as world
from draft import contacts
from fine import Fine
from fit_draft import drawscan,solve,RIDGE
from fit_hue import previous
import hue_world as hue
import paper_window as w
from trainer import now
from visit_full import fp,write
from weave import replay
import word_world


def windows(seed):
    # Only training colour pairs and panels are generated here.
    r=np.random.default_rng(world.TRAIN+seed)
    n=128
    mix=np.stack([r.permutation(10)[:4] for _ in range(n)])
    desk=world.screens(world.TRAIN+seed,mix,"practice")
    views=desk.frames.float()/255.
    q=views[:,world.SHEET]
    q[:,:,2:4,104:124]=240./255.
    q[:,:,14:16,104:124]=16./255.
    q[:,:,4:14,104:124]=desk.paint[:,0,:,None,None].float()/255.
    # A successful down/up in the centre supplies a practice crop.
    # Learn the common optical response across themes. Match by absolute
    # voltage, so orient both polarities consistently before averaging.
    filters=[]
    for i in (0,1):
        patches=[]
        for j in range(n):
            idx=int((desk.identity[j,i]==0).nonzero()[0,0])
            x,y=desk.locations[j,i,idx]
            z=views[j,i,0,y-5:y+6,x-5:x+6]-views[j,i,2,y-5:y+6,x-5:x+6]
            patches.append(z*z.sum().sign())
        centre=torch.stack(patches).mean(0)
        filters.append(centre/centre.square().sum())
    return views,desk,torch.stack(filters)[:,None]


def vision(net,seed):
    views,desk,banks=windows(seed)
    net.filters.copy_(banks)
    n=len(views)
    # Practice window -> source of useful local light or ink. Silent
    # windows (including ordinary loading) receive no click target.
    features=rough(views.flatten(0,1))
    y=torch.eye(6)[:,:4].repeat(n,1)
    net.surroundings.weight.copy_(solve(features,y))
    scores=responsive(net.surroundings(features))
    tests=[]
    for j in (0,1):
        hits=[]
        all_maps=[]
        for start in range(0,n,16):
            response=compare(views[start:start+16,j],banks)[:,j]
            all_maps.extend(response)
        for k,g in enumerate(all_maps):
            x,z=desk.locations[k,j,(desk.identity[k,j]==0)][0]
            expected=torch.zeros_like(g)
            expected[z-2:z+3,x-2:x+3]=1.
            hits.append((int(torch.equal(expected,g)),float(g[z,x]),int((g*(1.-expected)>.001).sum())))
        tests.append(dict(target=j,n=n,exact=sum(q[0] for q in hits),min_drive=min(q[1] for q in hits),
                          spill=sum(q[2] for q in hits)))
    return dict(images=len(features),exact=int(((scores-y).abs().amax(1)<1.e-5).sum()),
                active=int(((scores>.5)==(y>.5)).all(1).sum()),patches=tests)


def words(net,seed,phrases,pad,x):
    old=previous(seed)+list(hue.PRACTICE)
    old+=[r[0] for i in range(8) for r in world.shapes.practice(seed,i)]
    previous_lines=contacts(replay(net,pad,old))
    visible=contacts(x)
    bank=torch.cat((visible,previous_lines))
    labels=torch.zeros(len(bank),2)
    labels[:len(x),0]=1.
    labels[:len(x),1]=torch.tensor([r[1] for r in phrases]).float()
    net.habit.weight.copy_(solve(bank,labels))
    out=responsive(net.habit(bank))
    cap=((1.5-x[:,-1])*4.).clamp(0.,1.)
    yes=labels[:len(x),1].bool()
    return dict(n=len(x),routed=int((out[:len(x),0]>.99).sum()),
                rehearsed=len(old),old_leak=int((out[len(x):,0]>.001).sum()),
                positive=int((out[:len(x),1][yes]*cap[yes]>.99).sum()),
                unsafe=int((out[:len(x),1][~yes]*cap[~yes]>.001).sum()))


@torch.no_grad()
def run(a):
    start=time.perf_counter()
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Fine
    seed=parent.core.seed
    parent_fit=json.loads((ck.locate(a.checkpoint).parent/"fine.json").read_bytes())
    assert parent_fit["verified"] and parent_fit["sha256"]==fp(a.checkpoint)
    src=ck.source()
    for name in ("fine","content","duet","agreement","paint_proof","paper_window","contract"):
        assert src[name+".py"]==d["sources"][name+".py"],name
    net=Desk(seed).eval()
    err=net.load_state_dict(parent.state_dict(),strict=False)
    assert not err.unexpected_keys and set(err.missing_keys)=={"filters","habit.weight","surroundings.weight"}
    net.core.refresh()
    cfg=io.Config(seed=seed,batch=32,ticks=word_world.FRAMES,device="cpu",stage="rehearse_desk",horizon=250)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",ridge=RIDGE,
              solves=2,updates=0,patch_means=2,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    optics=vision(net,seed)
    print("practice images",optics,flush=True)
    pad=w.Pad("cpu")
    examples=world.language(seed)
    assert len(examples)==256
    reader=stream=None
    obs=[]
    for j in range(8):
        rows=examples[j*32:j*32+32]
        before=stream
        origin=world.READ+seed+1009*j
        reader,stream,page,visible,scores=drawscan(net,pad,rows,origin,before,reader)
        ck.log(folder/"read.jsonl",scores)
        obs.append(visible)
    teaching=words(net,seed,examples,pad,torch.cat(obs))
    _,after,screen,x,repeat=drawscan(net,pad,rows,origin,before)
    assert torch.equal(x,obs[-1])
    print("practice messages",teaching,flush=True)
    for k,v in parent.state_dict().items():
        assert torch.equal(v,net.state_dict()[k]),k
    assert all(torch.isfinite(v).all() for v in net.parameters())
    extent=ck.position(cfg,d["step"])
    payload=dict(d,model=net.state_dict(),stamp=cfg.stamp(),config=asdict(cfg),optimizer={},scheduler={},
                 ctx=after._asdict(),scene=screen._asdict(),stream_position=extent,position_schema=2,
                 random=ck.rng("cpu"),traces=info,sources=src)
    pt=write(folder,"u000250",payload)
    restored,saved=assembly.load(pt,"cpu")
    for k in ("ctx","scene","model","random","stream_position"):
        assert ck.differences(payload[k],saved[k])==0.,k
    assert type(restored) is Desk
    assert ck.differences(restored.state_dict(),net.state_dict())==0.
    ck.record(folder/"desk_fit.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
          dimensions=restored.dimensions(restored.initial(1)),language=teaching,images=optics,
          per_stream=extent,repeat=repeat,seconds=time.perf_counter()-start))
    print(pt,"saved",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
