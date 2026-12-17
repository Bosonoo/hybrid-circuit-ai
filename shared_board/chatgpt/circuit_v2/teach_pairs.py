"""V2PAIRS. Same physical exposure, weights, labels and optimizer as V2POWER.

Only the distributions of the printed practice examples change. Keep
teach_words.py and its logged sources unchanged for their own replay.
"""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.nn import functional as F

import assembly
import checkpoint as ck
import contract as io
from key_phase import Phased
import paper_window as w
import surface
from trainer import now
from word_contact import unpack
from word_power import Evidence
import word_pairs as pairs
from teach_words import printed
import word_world as env


def prepare(item,device):
    base,d=assembly.load(item,"cpu")
    assert type(base) is Phased
    net=Evidence(base.core.seed)
    marks=net.load_state_dict(base.state_dict(),strict=False)
    assert not marks.unexpected_keys
    assert set(marks.missing_keys)=={"retina.directions","retina.discharge.weight","retina.discharge.bias"}
    net.core.refresh()
    net.requires_grad_(False)
    net.retina.discharge.requires_grad_(True)
    with torch.no_grad():
        # Training-only optical prototypes from the previous hand lesson.
        # The no-press example contributes a neutral, uncharged direction.
        ink=surface.chart("cpu")[:4].flatten(1)
        directions=(ink-ink.mean(1,keepdim=True))*4.*.31
        directions[0].zero_()
        net.retina.directions.copy_(directions)
    return net.to(device).eval()


@torch.no_grad()
def collect(net,pad,curriculum=pairs):
    state=None
    runner=None
    x=[]
    y=[]
    texts=[]
    logs=[]
    for j in range(8):
        origin=env.PRACTICE+1009*j+net.core.seed
        words,roles=curriculum.practice(net.core.seed,j)
        sheet=env.sheet(pad,words,origin)
        if runner is None:
            runner=w.Loop(net,pad,sheet)
        before=w.initial(net,sheet,state)
        prev=before.live.charges.links.clone()
        state,tape=runner.run(sheet,before,env.FRAMES)
        read=printed(pad,tape)
        x.append(unpack(state.live.retina)[0].clone())
        y.append(torch.as_tensor(roles,device=pad.device))
        texts.extend(words)
        logs.append(dict(origin=origin,n=len(read),
                exact=sum(q==r["heard"] and r["end"]==1 for q,r in zip(words,read)),
                touched=int((state.live.charges.links!=prev).sum()),
                **{k:sum(r[k] for r in read) for k in ("keys","buttons","applied","motion")}))
    return torch.cat(x),torch.cat(y),state,sheet,logs,len(set(texts))


def train(a,curriculum=pairs):
    curriculum.validate()
    net=prepare(a.checkpoint,a.device)
    seed=net.core.seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    source=ck.source()
    pad=w.Pad(a.device)
    cfg=io.Config(seed=seed,batch=128,ticks=env.FRAMES,stage="rehearse_power",
                horizon=250,device=a.device,lr=.01)
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,stage=cfg.stage,
           first=1,last=250,device=a.device,curriculum=curriculum.__name__,sources=source,at=now(),os_input=False,usd=0,
           dimensions=net.dimensions(net.initial(1))))
    start=time.perf_counter()
    x,y,state,sheet,rows,distinct=collect(net,pad,curriculum)
    wall=time.perf_counter()-start
    ck.record(folder/"practice.json",dict(lessons=rows,distinct=distinct,elapsed=wall))
    assert torch.equal(y.bincount(),torch.full((4,),256,device=a.device))
    assert all(q["touched"]==q["applied"]==q["buttons"]==0 for q in rows)
    params=list(net.retina.discharge.parameters())
    opt=torch.optim.Adam(params,lr=cfg.lr,foreach=False,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    count=lambda: int((net.retina.evidence(x).argmax(-1)==y).sum())
    initial=count()
    for step in range(1,251):
        opt.zero_grad(set_to_none=True)
        pred=net.retina.evidence(x)
        loss=F.cross_entropy(pred,y)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1,10,25,50,100,150,200,250):
            ck.log(folder/"steps.jsonl",dict(step=step,grad=float(grad),loss=float(loss.detach()),correct=count()))
    final=count()
    doc=dict(initial=initial,final=final,n=len(y),distinct=distinct,
             exact=sum(z["exact"] for z in rows),keys=sum(z["keys"] for z in rows),
             buttons=sum(z["buttons"] for z in rows),motion=sum(z["motion"] for z in rows))
    path=ck.save(folder,net,opt,sched,state._asdict(),sheet._asdict(),cfg,250,source,
             dict(parent=a.checkpoint,practice=doc))
    pt=ck.reference(path)
    restored,d=assembly.load(pt,"cpu")
    assert ck.differences(restored.state_dict(),d["model"])==0
    assert ck.differences(net.cpu().state_dict(),d["model"])==0
    ck.record(folder/"summary.json",dict(seed=seed,through=250,step=250,seconds=wall,
        elapsed=time.perf_counter()-start,checkpoint=pt,verified=True,per_stream=8*env.FRAMES,
        **doc,usd=0))
    print(pt,doc,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    train(cli.parse_args())
