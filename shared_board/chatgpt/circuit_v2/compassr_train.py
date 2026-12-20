"""COMPASSR. Interleave the exact original batches and retain the full optimiser schedule."""
from pathlib import Path
import argparse
import io
import sys
import copy
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compass_train as original
from compass_train import (parent,new,opening,optimize,update,store,load,assign,digest,raw_weights,
        PARENTS,MODES,setup,INITIAL,STEPS,weights,signature,old,receipt)
from compass_world import make,seal,d,Display

SEED=7310579
FRESH=("further","inverse")


def position(k):
    """Absolute lesson index in COMPASS, one-based."""
    assert 1<=k<=STEPS
    j,p=divmod(k-1,4)
    return 1201+j if p==3 else 3*j+p+1


def added(deck):
    assert deck in FRESH
    src=d.choose(np.random.default_rng(SEED),d.TEST_PAIRS,"added")
    r=np.random.default_rng(SEED+1)
    signs=r.integers(2,size=(d.TEST_PAIRS,2,2))*2-1
    layout=d.BUTTONS+np.repeat(signs*np.array([7,5]),2,axis=0)
    t=src["tracks"].shape[1]
    n=len(src["start"])
    if deck=="inverse":
        src["marks"][:,t:,3:]=src["marks"][:,t:,3:][:,:,::-1].copy()
        src["side"]=1-src["side"]
    labels=np.full((n,2),-1)
    for j,letter in enumerate(d.LETTERS):
        labels[(src["marks"][:,t,3:]==d.PATTERN[letter]).all((2,3))]=j
    assert (labels>=0).all() and np.array_equal(labels[np.arange(n),src["side"]],src["answer"])
    return dict(src,positions=layout,permit=np.ones((n,d.TALK),bool),legend=labels)


def config(ref,arm,i):
    cfg=original.config(ref,arm,i)
    cfg["labels"]=SEED
    cfg["presentation"]=signature([position(k) for k in range(1,STEPS+1)])
    cfg["panels"].update({deck:d.proof(added(deck)) for deck in FRESH})
    cfg["code"]["compassr_train"]=receipt("compassr_train")
    return cfg


def folder(root,arm,seed):
    return root/("v2compassrfit"+arm+str(seed))


def fit(root,arm,seed):
    setup("cpu",INITIAL+seed)
    core,ref=parent(root,arm,seed)
    matrix=core.matrix()
    cfg=config(ref,arm,seed)
    before=original.folder(root,arm,seed)
    record=load(before/"result.json")
    assert original.config(ref,arm,seed)==load(before/"settings.json")
    assert record["config"]==signature(original.config(ref,arm,seed))
    previous=record["history"]
    assert len(previous)==STEPS and sorted(position(k) for k in range(1,STEPS+1))==list(range(1,STEPS+1))
    p=folder(root,arm,seed)
    p.mkdir(exist_ok=True)
    if not (p/"settings.json").exists():
        store(p/"settings.json",cfg)
    assert load(p/"settings.json")==cfg
    if (p/"result.json").exists():
        assert load(p/"result.json")["config"]==signature(cfg)
        return
    nets={m:new(seed) for m in MODES}
    opts={m:optimize(net) for m,net in nets.items()}
    history=[]
    t=time.monotonic()
    times={m:0. for m in nets}
    exact=[]
    for k in range(1,STEPS+1):
        source=position(k)
        world=make("practice",seed,source)
        assert d.proof(world)==previous[source-1]["scene"]
        cam,state=opening(core,matrix,world)
        row=dict(step=k,scene=d.proof(world),prior=source)
        for m,net in nets.items():
            t0=time.monotonic()
            row[m]=update(core,matrix,net,m,opts[m],k,copy.deepcopy(cam),state)
            times[m]+=time.monotonic()-t0
            if k<4:
                assert row[m]==previous[k-1][m]
            if 100<k<=110:
                duplicate=update(core,matrix,twins[m],m,others[m],k,copy.deepcopy(cam),state)
                assert duplicate==row[m]
                for a,b in zip(net.parameters(),twins[m].parameters(),strict=True):
                    assert torch.equal(a,b)
                    x,y=opts[m].state[a],others[m].state[b]
                    assert set(x)==set(y) and all(torch.equal(x[j],y[j]) for j in x)
        history.append(row)
        if k==100:
            buf=io.BytesIO()
            torch.save({m:(v.state_dict(),opts[m].state_dict()) for m,v in nets.items()},buf)
            buf.seek(0)
            saved=torch.load(buf,map_location="cpu",weights_only=True)
            twins={m:new(seed) for m in nets}
            others={m:optimize(v) for m,v in twins.items()}
            for m in nets:
                twins[m].load_state_dict(saved[m][0])
                others[m].load_state_dict(saved[m][1])
        if 100<k<=110:
            exact.append(k)
        if k in (1,110,400,800,1200,1600):
            print(arm,seed,k,*(round(row[m]["loss"],4) for m in nets),round(time.monotonic()-t,2),flush=True)
    assert exact==list(range(101,111)) and old.compare(core)==ref["parent"]
    for m,net in nets.items():
        name=p/(m+".f32")
        if not name.exists():
            weights(name,net)
        assert digest(name)==history[-1][m]["digest"]
    store(p/"result.json",dict(config=signature(cfg),times=times,seconds=time.monotonic()-t,
         history=history,restart=exact))


def restore(root,arm,seed):
    setup("cpu",INITIAL+seed)
    core,ref=parent(root,arm,seed)
    cfg=config(ref,arm,seed)
    p=folder(root,arm,seed)
    assert load(p/"settings.json")==cfg
    record=load(p/"result.json")
    assert record["config"]==signature(cfg) and record["restart"]==list(range(101,111))
    nets={}
    for m in MODES:
        nets[m]=new(seed)
        assign(p/(m+".f32"),nets[m])
        assert raw_weights(nets[m])==record["history"][-1][m]["digest"]
        nets[m].eval().requires_grad_(False)
    return core,nets,cfg


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    fit(**vars(cli.parse_args()))
