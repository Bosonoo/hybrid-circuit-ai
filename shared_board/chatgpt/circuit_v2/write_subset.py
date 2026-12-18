"""Interchange native write offsets only. No gradient, interpolation or gate labels.

Each row has constant weights for the entire visit, including the final question.
Broadcasting independent four-value constants avoids 16 separate process starts.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch import nn
import assembly
import checkpoint as ck
from fit_mature import parent_check
from fit_quill import PARAM
import quill_world as w
import recall_test as r
import release
from trainer import now
from visit_full import fp


WIDTH=4


def mixed(source,fit,masks):
    assert source.shape==fit.shape==(4,)
    bits=((torch.tensor(masks)[:,None]>>torch.arange(4))&1).bool()
    return torch.where(bits,fit,source)


@contextmanager
def supply(net,parameters,n):
    bank=net.core.cfb.links
    saved=bank.w_b
    try:
        bank.w_b=nn.Parameter(parameters.repeat_interleave(n,0)[:,None,:],requires_grad=False)
        yield net.core
    finally:
        bank.w_b=saved


def panel(net,parameters,masks,names):
    with supply(net,parameters,len(names)) as core:
        values=names*len(masks)
        changed=(names[1:]+names[:1])*len(masks)
        hello,_=r.turn(core,core.initial(len(values)),"Hello.")
        early,_=r.turn(core,hello,r.hear(values))
        corrected,_=r.turn(core,early,r.hear(changed,True))
        rows=[]
        for base,answer,prefix in [(early,values,""),(corrected,changed,"corrected_")]:
            pic,_=r.turn(core,base,r.PICTURE)
            final,_=r.turn(core,pic,r.CUP)
            for k,question,expected in (("late",r.QUESTION,r.wishes(answer)),
                    ("drawing","Draw my picture.",[r.DRAW]*len(values)),
                    ("ball","Where is the ball?",[r.CUP]*len(values))):
                _,said=r.turn(core,final,question)
                for i,mask in enumerate(masks):
                    item=slice(len(names)*i,len(names)*(i+1))
                    rows.append(dict(mask=mask,test=prefix+k,n=len(names),
                             exact=sum(a==b for a,b in zip(said[item],expected[item],strict=True)),
                             answer=said[item]))
    return rows


def fixture(net,values,masks,base):
    with supply(net,values,1) as core:
        st=core.initial(len(masks))
        answers=[[] for _ in masks]
        for question in base["questions"]:
            st,said=r.turn(core,st,question)
            for column,a in zip(answers,said,strict=True):
                column.append(a)
    result=[]
    for identify,reply in zip(masks,answers,strict=True):
        correct=[x==y for x,y in zip(reply,base["wanted"],strict=True)]
        result.append(dict(mask=identify,answer=reply,exact=sum(correct),good=correct))
    return result


def validate(prior,history,grade,m):
    name="parent" if m==0 else "fit"
    def read(label):
        return json.loads((prior/(name+"_"+label+".json")).read_bytes())
    targets=read("fixture")["answers"]
    measure=next(x for x in history if x["mask"]==m)
    assert measure["answer"]==targets,(m,measure["answer"],targets)
    for part,bank in (("short","familiar"),("long","long")):
        original=read(part)
        for entry in grade[part]:
            if entry["mask"]!=m:
                continue
            reply=[x["answer"] for x in original["rows"] if x["part"]==bank and x["test"]==entry["test"]]
            assert entry["answer"]==reply,(entry,reply)


@torch.no_grad()
def run(a):
    start=time.perf_counter()
    net,stored=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    prior=ck.private(a.prior)
    input_meta=json.loads((prior/"settings.json").read_bytes())
    assert input_meta["inputs"]["fit"]==a.checkpoint and input_meta["seed"]==seed
    assert (prior/"verdict.json").is_file()
    parent,d=assembly.load(input_meta["inputs"]["parent"],"cpu")
    assert set(d["model"])==set(stored["model"])
    assert [name for name in d["model"] if not torch.equal(d["model"][name],stored["model"][name])]==[PARAM]
    assert all(fp(path)==input_meta["digest"][key] for key,path in input_meta["inputs"].items())
    assert parent_check(a.checkpoint,"quill.json")["verified"]
    release.legacy().cl.FAST["on"]=False
    first=d["model"][PARAM]
    last=stored["model"][PARAM]
    old=json.loads((release.HOME/"release.json").read_bytes())["fixtures"][seed-1]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=seed,prior=a.prior,inputs=input_meta["inputs"],
        digest=input_meta["digest"],device="cpu",os_input=False,usd=0.,updates=0,batch=WIDTH,
        sources=ck.source(),at=now(),parameter=PARAM,privileged="fixed subset replay only"))
    order=[0,15,1,14]+[i for i in range(2,14)]
    assert sorted(order)==list(range(16))
    for j in range(0,16,WIDTH):
        masks=order[j:j+WIDTH]
        current=mixed(first,last,masks)
        history=fixture(net,current,masks,old)
        grades={}
        for part,names in (("short",r.FAMILIAR),("long",w.LONG)):
            grades[part]=panel(net,current,masks,names)
        if j==0:
            for m in (0,15):
                validate(prior,history,grades,m)
        assert torch.equal(net.core.cfb.links.w_b,last)
        ck.record(folder/f"masks_{j}.json",dict(order=masks,fixture=history,**grades,
                       verified=j==0,elapsed=time.perf_counter()-start))
        print(seed,masks,[x["exact"] for x in history],
              [x["exact"] for x in grades["short"] if x["test"]=="late"],
              [x["exact"] for x in grades["long"] if x["test"]=="late"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--prior",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
