"""V2BRIEF. Fit a single conductance against a compact practice explanation.

A supervised training transform. No lexicon or example search in the policy.
Use a freshly solved row only, with no borrowed moments from the old row.
"""
from pathlib import Path
import sys
import argparse
import time
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import balance
from barrier import Barrier
import checkpoint as ck
from fit_barrier import frames,project,test
from paper_window import Pad
from trainer import now
from visit_full import write,fp
from weave import M
from word_contact import unpack,BASE,D


RIDGE=.01
THRESHOLD=.60
GAIN=12.


def cover(index,labels,size,specific=False):
    bits=torch.zeros(len(index),size+1,dtype=torch.bool)
    bits.scatter_(1,index.masked_fill(index<0,size),True)
    bits=bits[:,:size]
    blocked=(labels==0)
    eligible=(bits[blocked].sum(0)>=2)&~bits[~blocked].any(0)
    active=torch.zeros_like(eligible)
    remaining=blocked.clone()
    counts=[]
    while remaining.any():
        n=bits[remaining].sum(0)*eligible
        if specific:
            # Never let repetition outweigh covering one more example.
            ranks=n*(len(labels)+1)-bits[blocked].sum(0)
        else:
            ranks=n
        i=int(ranks.argmax())
        if n[i]==0:
            break
        counts.append(int(n[i]))
        active[i]=True
        remaining&=~bits[:,i]
    assert not (bits[~blocked]&active).any()
    return active.float(),dict(patterns=size,eligible=int(eligible.sum()),inhibitory=int(active.sum()),
              denied_seen=int(blocked.sum()),positive_seen=int((~blocked).sum()),
              uncovered=int(remaining.sum()),contributions=counts)


def calibrate(patterns,target):
    x=patterns.double()
    gram=x @ x.T
    theta=x.T @ torch.linalg.solve(gram+RIDGE*torch.eye(len(x),dtype=x.dtype),target.double())
    return GAIN*theta.float(),-GAIN*THRESHOLD


@torch.no_grad()
def fit(a):
    start=time.perf_counter()
    net,d=assembly.load(a.checkpoint,"cpu")
    src=ck.source()
    assert type(net) is Barrier and d["step"]==250
    for path in ("fit_barrier","weave","barrier","word_contact","word_world","word_pairs","balance","inhibit"):
        key=path+".py"
        assert src[key]==d["sources"][key],path
    parent=ck.locate(a.checkpoint).parent
    verified=json.loads((parent/"summary.json").read_text())
    assert verified["verified"] and not verified["local"]
    assert verified["exact"]==verified["n"]==1024 and verified["after"]["gap"]<1.e-5
    practice=json.loads((parent/"practice.json").read_text())
    assert len(practice["lessons"])==8
    assert all(r["exact"]==128 and not any(r[k] for k in ("buttons","keys","motion","applied","touched"))
               for r in practice["lessons"])
    seed=net.core.seed
    pad=Pad("cpu")
    lessons=[balance.practice(seed,j) for j in range(8)]
    text=sum((lines for lines,_ in lessons),[])
    labels=torch.tensor([int(k) for _,roles in lessons for k in roles])
    trace,patterns,index=frames(net,pad,text)
    before=project(net,pad,text)
    last=unpack(d["ctx"]["live"].retina)[0]
    gap=float((before[-len(last):]-last).abs().max())
    assert gap<1.e-5
    target,info=cover(index,labels,len(patterns),a.specific)
    info['specific']=a.specific
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(at=now(),seed=seed,checkpoint=a.checkpoint,sha256=fp(a.checkpoint),
        device="cpu",os_input=False,usd=0,sources=src,gain=GAIN,ridge=RIDGE,threshold=THRESHOLD,
        specific=a.specific,step_inherited=250,updates=0,solves=1,observations_reused=True,supervision="greedy cover of denied observations"))
    ck.record(folder/"practice.json",practice)

    def count(x):
        return int((net.retina.evidence(x).argmax(1)==labels).sum())
    initial=count(before)
    w,b=calibrate(patterns,target)
    layer=net.retina.discharge
    layer.weight[0].zero_()
    layer.weight[0,:M].copy_(w)
    layer.bias[0]=b
    for name,v in net.state_dict().items():
        old=d["model"][name]
        assert torch.equal(old[1:],v[1:]) if name.startswith("retina.discharge.") else torch.equal(old,v)
    after=project(net,pad,text)
    assert torch.equal(trace[:,:-1],after[:,:-1])
    final=count(after)
    ctx=dict(d["ctx"])
    live=ctx["live"]
    act=live.retina.activity.clone()
    act[:,BASE+D-1]=after[-len(act):,-1]
    ctx["live"]=live._replace(retina=live.retina._replace(activity=act))
    doc=dict(d,model=net.state_dict(),ctx=ctx,sources=src,optimizer={},scheduler={},
             random=ck.rng("cpu"),traces=dict(parent=a.checkpoint,parent_sha=fp(a.checkpoint),
             projection="cover",updates=0,solves=1,info=info,gain=GAIN,ridge=RIDGE,threshold=THRESHOLD))
    pt=write(folder,"u000250",doc)
    restored,doc2=assembly.load(pt,"cpu")
    assert ck.differences(restored.state_dict(),net.state_dict())==0.
    assert ck.differences(doc2["ctx"],ctx)==0.
    measured=test(restored,pad,text[-128:])
    ck.record(folder/"summary.json",dict(seed=seed,through=250,step=250,inherited=True,
       checkpoint=pt,updates=0,solves=1,verified=True,per_stream=doc["stream_position"],
       n=len(text),exact=len(text),distinct=len(set(text)),local_patterns=len(patterns),support=info,
       initial=initial,final=final,practice_gap=gap,after=measured,reused=True,seconds=0.,
       elapsed=time.perf_counter()-start,keys=0,motion=0,buttons=0,usd=0))
    print(pt,info,initial,final,measured,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--specific",action="store_true")
    fit(cli.parse_args())
