"""V2LOCALR. Credit for a local current derived from practice permissions.

No runtime dictionary. The local contact is unchanged. Reuse the measured
practice exposure only if every optical record was correct and its source,
clock and pre-fit numerical replay were verified. The new optimizer starts
at zero on the original training state, not from the fitted projection.
"""
import argparse
import json
from dataclasses import replace,asdict
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import assembly
import balance
import checkpoint as ck
import contract as io
from fit_inhibit import local_patterns,sum_current,peaks,trace_features,regroup
from inhibit import Local
import paper_window as w
from trainer import now
from word_contact import BASE,D


def checked(a):
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net) is Local and d["step"]==250
    source=ck.source()
    for file in ("balance","word_world","word_pairs","inhibit","word_contact","word_power",
                 "paper_window","fit_inhibit","teach_pairs","teach_words"):
        assert source[file+".py"]==d["sources"][file+".py"],file
    folder=ck.locate(a.checkpoint).parent
    def read(name):
        return json.loads((folder/name).read_text(encoding="utf-8"))
    lessons=read("practice.json")["lessons"]
    final=read("summary.json")
    assert final["verified"] and final["seed"]==net.core.seed
    assert final["practice_gap"]<=1.e-5 and final["after"]["gap"]<=1.e-5
    assert len(lessons)==8 and sum(z["exact"] for z in lessons)==1024
    assert all(z["exact"]==z["n"]==128 and not any(z[k] for k in
                     ("motion","keys","applied","buttons","touched")) for z in lessons)
    pad=w.Pad("cpu")
    texts=[]
    targets=[]
    for j,record in enumerate(lessons):
        assert record["origin"]==balance.env.PRACTICE+1009*j+net.core.seed
        words,y=balance.practice(net.core.seed,j)
        texts.extend(words)
        targets.extend(y.tolist())
    assert len(set(texts))==final["distinct"]
    currents,index=local_patterns(net,pad,texts)
    x=sum_current(currents,index)
    # The saved stream is the last pre-fit capture, before an optimizer
    # could change the previously recorded observations.
    tail=d["ctx"]["live"].retina.activity[:,BASE:BASE+D-1]
    gap=float((x[-len(tail):,:-1]-tail).abs().max())
    assert gap<=1.e-5,gap
    net.requires_grad_(False)
    for p in net.retina.discharge.parameters():
        with torch.no_grad():
            p.zero_()
        p.requires_grad_(True)
    return net,d,currents,index,x,torch.tensor(targets),lessons,gap,len(set(texts))


def targets(index,actions,n):
    # Count distinct observations per phrase, never repetitions of the
    # same current within one phrase. Training-only derived local labels.
    present=torch.zeros(len(index),n+1,dtype=torch.bool)
    present.scatter_(1,index+1,True)
    present=present[:,1:]
    negative=present[actions==0].sum(0)
    positive=present[actions!=0].sum(0)
    retain=(negative>=2)&(positive==0)
    assert retain.any() and not retain.all()
    info=dict(denied_seen=int((present[:,retain].any(1)&(actions==0)).sum()),
              positive_seen=int((present[:,retain].any(1)&(actions!=0)).sum()),
              inhibitory=int(retain.sum()),patterns=n)
    return retain.float(),info


def fit(a):
    started=time.perf_counter()
    net,d,patterns,index,x,y,lessons,gap,distinct=checked(a)
    directory=ck.private(a.name)
    directory.mkdir(exist_ok=False)
    label,info=targets(index,y,len(patterns))
    cfg=replace(io.Config(**d["config"]),device="cpu")
    weights=.5*(label/label.sum()+(1.-label)/(1.-label).sum())
    src=ck.source()
    ck.record(directory/"settings.json",dict(seed=net.core.seed,stage=cfg.stage,
        config=asdict(cfg),checkpoint=a.checkpoint,at=now(),sources=src,extra="derived_local",
        os_input=False,usd=0,observations_reused=True))
    ck.record(directory/"practice.json",dict(lessons=lessons,distinct=distinct,reused=True,
                                            replay_gap=gap,elapsed=0.))
    params=list(net.retina.discharge.parameters())
    opt=torch.optim.Adam(params,lr=cfg.lr,foreach=False,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    base=trace_features(x)
    allowed=y!=0
    @torch.no_grad()
    def count():
        scores=regroup(peaks(net,patterns,index),net.retina.discharge(base)[:,1:])
        return int((scores.argmax(1)==y).sum())
    first=count()
    for j in range(1,251):
        opt.zero_grad(set_to_none=True)
        inhibition=net.retina.inhibit(patterns).flatten()
        loss1=(F.binary_cross_entropy_with_logits(inhibition,label,reduction="none")*weights).sum()
        loss2=F.cross_entropy(net.retina.discharge(base)[allowed,1:],y[allowed]-1)
        loss=(loss1+loss2)*.5
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if j in (1,10,25,50,100,150,200,250):
            ck.log(directory/"steps.jsonl",dict(step=j,loss=float(loss.detach()),correct=count(),
                    grad=float(grad),inhibition=float(loss1.detach()),gesture=float(loss2.detach())))
    stats=dict(initial=first,final=count(),n=1024,distinct=distinct,exact=1024,motion=0,
               keys=0,buttons=0,practice_gap=gap,local_patterns=len(patterns),reused=True)
    for key,val in net.state_dict().items():
        if not key.startswith("retina.discharge."):
            assert torch.equal(val,d["model"][key]),key
    pt=ck.reference(ck.save(directory,net,opt,sched,d["ctx"],d["scene"],cfg,250,src,
        dict(parent=d["traces"]["parent"],replayed_from=a.checkpoint,practice=stats,support=info)))
    model,new=assembly.load(pt,"cpu")
    assert ck.differences(model.state_dict(),net.state_dict())==0
    ck.record(directory/"summary.json",dict(seed=net.core.seed,through=250,step=250,
        seconds=0.,elapsed=time.perf_counter()-started,checkpoint=pt,verified=True,per_stream=448,
        **stats,support=info,usd=0))
    print(pt,info,stats,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    fit(cli.parse_args())
