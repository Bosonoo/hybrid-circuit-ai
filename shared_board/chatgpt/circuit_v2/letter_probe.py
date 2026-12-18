"""Training-only question about the information in native V2 charges.

The passive measurements do not change any transition. A second arm
receives the right acknowledgement as an explicit intervention. No
fitted readout is used in a reply or in the hand.
"""
import argparse
from collections import Counter
import hashlib
import itertools
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
from fit_mature import parent_check
import recall_test as r
import release
from trainer import now
from visit_full import fp


CAPITAL="AJKMERTL"
SMALL="aeioumns"
RIDGE=.001
BATCH=32
ORDER=20391073


def alphabet():
    cases=[]
    for a,b,c in itertools.product(range(8),repeat=3):
        name=CAPITAL[a]+SMALL[b]+SMALL[c]
        if name not in r.NAMES:
            cases.append((name,(a,b,c),(a+2*b+c)%4==0))
    return cases


def spell(labels):
    return [CAPITAL[a]+SMALL[b]+SMALL[c] for a,b,c in labels]


def probe(x,y,test):
    # Solve a centred linear least-squares problem on practice alone.
    # The training contact kernel has mean diagonal one. A duplicate
    # voltage word is checked exactly before any regularisation.
    train=~test
    h=x[train].double()
    centre=h.mean(0)
    h-=centre
    energy=h.square().sum()/len(h)
    den=energy.clamp_min(1.e-12)
    target=F.one_hot(y[train],8).flatten(1).double()
    offset=target.mean(0)
    gram=(h @ h.T)/den
    solved=torch.linalg.solve(gram+RIDGE*torch.eye(len(gram),dtype=h.dtype),target-offset)
    z=x[test].double()
    potential=((((z-centre) @ h.T)/den) @ solved+offset).reshape(-1,3,8)
    predicted=potential.argmax(2)
    equal=(predicted==y[test])
    exact=equal.all(1)
    index=torch.randperm(len(z),generator=torch.Generator().manual_seed(ORDER))
    swap=torch.empty_like(index)
    swap[index]=index.roll(1)
    assert not torch.any(swap==torch.arange(len(z)))
    baseline=(predicted[swap]==y[test]).all(1)
    collision=Counter(hashlib.sha256(row.tobytes()).digest() for row in x[test].contiguous().numpy())
    return dict(n=len(z),train=int(train.sum()),positions=equal.int().sum(0).tolist(),
                exact=int(exact.sum()),shuffled=int(baseline.sum()),
                collisions=sum(n for n in collision.values() if n>1),energy=float(energy),
                predictions=spell(predicted.tolist()),rotation=swap.tolist())


def feed(model,state,seq):
    valid=torch.ones_like(seq,dtype=torch.bool)
    obs=state.v1.new_zeros(*seq.shape,160)
    after,output,_=model(obs,state,seq,valid)
    return after,output[:,-1]


def unroll(net,state,proposals):
    active=torch.ones(len(proposals),dtype=torch.bool)
    tokens=[]
    for j in range(r.CAP+1):
        char=proposals.argmax(1) if j<r.CAP else torch.zeros_like(active,dtype=torch.long)
        char=char*active
        tokens.append(char)
        live,proposals=feed(net,state,char[:,None])
        state=r.select(state,live,active)
        active=active&(char!=0)
        if not active.any():
            break
    dw=release.legacy().dw
    return state,[dw.decode(q[:q.index(0)]) for q in torch.stack(tokens,1).tolist()]


def collect(net,names):
    lang=release.legacy().dw
    for n in names:
        assert lang.decode(lang.encode(n).tolist())==n
    hello,greeting=r.turn(net,net.initial(len(names)),"Hello.")
    asking=r.hear(names)
    written,logits=feed(net,hello,r.encode(asking))
    spoken,reply=unroll(net,written,logits)
    expected=[r.reply(n) for n in names]
    target=torch.tensor(np.stack([lang.encode(a+"\n") for a in expected]),dtype=torch.long)
    assert (target[:,-1]==0).all()
    correct,_=feed(net,written,target)
    states={"before":written}
    replies={"greeting":greeting,"own":reply}
    for label,start in (("own",spoken),("forced",correct)):
        states[label+"_said"]=start
        _,replies[label+"_immediate"]=r.turn(net,start,r.QUESTION)
        picture,replies[label+"_picture"]=r.turn(net,start,r.PICTURE)
        latter,replies[label+"_cup"]=r.turn(net,picture,r.CUP)
        states[label+"_late"]=latter
        end,replies[label+"_late"]=r.turn(net,latter,r.QUESTION)
        states[label+"_answer"]=end
    return states,replies,hello


def read_states(z):
    layers=torch.cat((z.v1,z.v2,z.v3,z.v4),1)
    return dict(all_links=z.links,first_bank=z.links[:,:1536],voltage=layers)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,details=assembly.load(a.checkpoint,"cpu")
    stage=details["config"]["stage"].removeprefix("rehearse_")
    parent=parent_check(a.checkpoint,stage+".json")
    assert stage=="dock" and parent["seed"]==net.core.seed and parent["verified"]
    cases=alphabet()
    names,labels,held=zip(*cases,strict=True)
    test=torch.tensor(held,dtype=torch.bool)
    label=torch.tensor(labels,dtype=torch.long)
    assert spell(labels)==list(names) and len(set(names))==len(cases)
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    x=dict(seed=net.core.seed,stage=stage,checkpoint=a.checkpoint,sha256=fp(a.checkpoint),device="cpu",
        ridge=RIDGE,batch=BATCH,rotation=ORDER,upper=CAPITAL,lower=SMALL,n=len(cases),
        train=int((~test).sum()),held=int(test.sum()),updates=0,usd=0.,os_input=False)
    ck.record(root/"settings.json",dict(**x,sources=ck.source(),at=now()))
    began=time.perf_counter()
    bank={}
    spoken={}
    for k in range(0,len(cases),BATCH):
        subset=names[k:k+BATCH]
        state,replies,hello=collect(net.core,subset)
        if k==0:
            control,words=r.turn(net.core,hello,r.hear(subset))
            assert words==replies["own"] and ck.differences(state["own_said"],control)==0.
        for when,z in state.items():
            for kind,item in read_states(z).items():
                bank.setdefault((when,kind),[]).append(item.clone())
        for when,items in replies.items():
            spoken.setdefault(when,[]).extend(items)
        if k%128==0:
            print(a.name,"through",k+len(subset),flush=True)
    rows=[]
    for k,name in enumerate(names):
        wanted=r.wishes([name])[0]
        entry=dict(name=name,held=held[k],reply=r.reply(name),wanted=wanted)
        entry.update({lab:words[k] for lab,words in spoken.items()})
        rows.append(entry)
    ck.record(root/"replies.json",rows)
    rates={}
    exams=[e for e in rows if e["held"]]
    for tag in ("own","own_immediate","own_late","forced_immediate","forced_late"):
        rates[tag]=sum(q[tag]==q["reply" if tag=="own" else "wanted"] for q in exams)
    rates["wrong_identity"]=sum(q["own"].startswith("Okay, your dog's name is ") and q["own"]!=q["reply"] for q in exams)
    diagnostics=[]
    for (when,kind),batches in bank.items():
        signal=torch.cat(batches)
        score=probe(signal,label,test)
        baseline=rates["own_late"]
        if when.startswith("forced"):
            baseline=rates["forced_late"]
        n=score["n"]
        flag=(score["exact"]>=.90*n and score["shuffled"]<=.05*n and score["exact"]-baseline>=.20*n)
        diagnostics.append(dict(moment=when,contact=kind,width=signal.size(1),lead=flag,**score))
        print(when,kind,score["exact"],"of",n,"swap",score["shuffled"],flush=True)
    ck.record(root/"letter.json",dict(**x,seconds=time.perf_counter()-began,rates=rates,panels=diagnostics))
    print(a.name,rates,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
