"""Same 1,024 completed practice readings as V2SPLIT, under word contacts.
The original recorded label currents need to be exact before replay is used.
"""
import argparse
from dataclasses import replace,asdict
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import assembly
import balance
import checkpoint as ck
import contract as io
import learn_support
from inhibit import trace_features
import paper_window as w
from teach_words import printed
from trainer import now
from weave import Weave,replay
from word_contact import unpack,BASE,D
import word_world as env


@torch.no_grad()
def confirm(net,pad,texts):
    origin=env.PRACTICE+7*1009+net.core.seed
    lesson=env.sheet(pad,texts,origin)
    post,tape=w.Loop(net,pad,lesson).run(lesson,w.initial(net,lesson),env.FRAMES)
    reads=printed(pad,tape)
    actual=[r["heard"] for r in reads]
    assert all(r["end"]==1 and not any(r[k] for k in ("buttons","motion","keys","applied")) for r in reads)
    charge=unpack(post.live.retina)[0]
    measured=replay(net,pad,actual)
    gap=float((measured-charge).abs().max())
    assert gap<1.e-5,gap
    return dict(tested=len(actual),exact=sum(u==v for u,v in zip(texts,actual)),gap=gap)


def train(a):
    wall=time.perf_counter()
    old,d,currents,index,_,y,lessons,gap,distinct=learn_support.checked(a)
    seed=old.core.seed
    src=ck.source()
    cfg=replace(io.Config(**d["config"]),device="cpu",stage="rehearse_weave")
    net=Weave(seed)
    net.load_state_dict(old.state_dict(),strict=True)
    net.core.refresh()
    net.requires_grad_(False)
    net.retina.discharge.requires_grad_(True)
    net.eval()
    pad=w.Pad("cpu")
    rows=[balance.practice(seed,j) for j in range(8)]
    text=[t for group,l in rows for t in group]
    truth=torch.tensor([int(r) for group,l in rows for r in l])
    assert torch.equal(y,truth) and len(text)==1024
    assert not any(bool(torch.count_nonzero(q)) for q in net.retina.discharge.parameters())
    x=replay(net,pad,text)
    # Restore the original inherited end-of-lesson state with the new trace.
    # The replayed sensor is silent during reading. Only this one slice changes.
    ctx=dict(d["ctx"])
    live=ctx["live"]
    activity=live.retina.activity.clone()
    activity[:,BASE:BASE+D]=x[-len(activity):]
    ctx["live"]=live._replace(retina=live.retina._replace(activity=activity))
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(seed=seed,stage=cfg.stage,config=asdict(cfg),checkpoint=a.checkpoint,
        sources=src,at=now(),os_input=False,observations_reused=True,usd=0,
        dimensions=net.dimensions(net.initial(1))))
    ck.record(out/"practice.json",dict(lessons=lessons,distinct=distinct,elapsed=0.,reused=True,replay_gap=gap))
    params=list(net.retina.discharge.parameters())
    opt=torch.optim.Adam(params,lr=cfg.lr,foreach=False,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    allowed=y>0
    positive=torch.nonzero(allowed).flatten()
    target=(~allowed).float()[:,None]
    weight=x.new_tensor([3.])
    base=trace_features(x)

    @torch.no_grad()
    def correct():
        return int((net.retina.evidence(x).argmax(1)==y).sum())

    first=correct()
    for j in range(1,251):
        opt.zero_grad(set_to_none=True)
        pred=net.retina.discharge(base)
        denial=F.binary_cross_entropy_with_logits(pred[:,:1],target,pos_weight=weight)
        gesture=F.cross_entropy(pred[positive,1:],y[positive]-1)
        loss=(denial+gesture)*.5
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if j in (1,10,25,50,100,150,200,250):
            ck.log(out/"steps.jsonl",dict(step=j,loss=float(loss.detach()),grad=float(grad),
                   correct=correct(),inhibition=float(denial.detach()),gesture=float(gesture.detach())))
    stats=dict(initial=first,final=correct(),n=len(text),distinct=distinct,exact=1024,keys=0,
               motion=0,buttons=0,practice_gap=gap,local_patterns=len(currents),reused=True)
    for name,value in net.state_dict().items():
        if not name.startswith("retina.discharge."):
            assert torch.equal(value,d["model"][name]),name
    pt=ck.reference(ck.save(out,net,opt,sched,ctx,d["scene"],cfg,250,src,
        dict(parent=d["traces"]["parent"],replayed_from=a.checkpoint,practice=stats)))
    model,new=assembly.load(pt,"cpu")
    assert ck.differences(model.state_dict(),net.state_dict())==0.
    check=confirm(model,pad,text[-128:])
    ck.record(out/"summary.json",dict(seed=seed,through=250,step=250,seconds=0.,elapsed=time.perf_counter()-wall,
        checkpoint=pt,verified=True,per_stream=448,**stats,after=check,usd=0))
    print(pt,stats,check,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    train(p.parse_args())
