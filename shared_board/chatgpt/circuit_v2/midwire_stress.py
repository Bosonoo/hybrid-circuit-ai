"""MIDWIRE. Score all 24 students once both fitting directions are verified.

All corrections use the model's own current background state. No stored lecture
or target is ever fed into the closed-loop comparison.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import midwire_fit as fit
from midwire_fit import PLANS, START, original, previous
from pairwire import table
from masswire_stress import channel, project, code, pair


def guard(d):
    previous.guard(d)
    if time.monotonic()-START >= 3600:
        raise RuntimeError("One-hour evaluation limit")


def confirmed(d):
    courses={}
    for i,a in PLANS:
        base=fit.receipt(d,i,a)
        assert base==json.loads(fit.target(d,i,a,"again.json").read_bytes())
        fit.read(d,i,a)
        q=base["fit"]
        assert q["seed"]==i and q["arm"]==a and len(base["log"])==q["steps"]==512
        assert previous.pack(r["end"] for r in base["log"])==q["saves"]
        assert previous.pack(r["new"] for r in base["log"])==q["course"]
        assert courses.setdefault(i,q["course"])==q["course"]
        yield q


def panel(net,tag,reverse):
    y=original.deck.panel(96)[1][-1]
    rec,_=original.panel(net,96,reverse)
    ref=previous.reference("receipts",1,tag["arm"],96)
    assert all(rec[k]==ref[k] for k in ("evidence","target"))
    hashes=dict(**tag,**{k:rec[k] for k in ("tape","choices","evidence","target")})
    truth=code(y)
    data=[dict(**tag,j=k//12,truth=truth[k:k+12],picked=rec["final"][k:k+12],
               unbroken=sum(x==97 for x in rec["first"][k:k+12]))
          for k in range(0,1536,12)]
    assert sum(c==d for c,d in zip(truth,rec["final"]))==rec["stats"][-1]["right"]
    return hashes,data


def record(tag,n,mask,value):
    return dict(**tag,n=n,mask=mask,open=code(value[0]),first=code(value[1]),
                second=code(value[2]))


def full(net,tag,reverse):
    order=torch.arange(36)
    if reverse:
        order=order.flip(0)
    labels=[pair.histories(6)[k] for k in order]
    v,y=pair.cues(6,labels)
    assert len(labels)==36 and y[:,order][:,19].tolist()==[0,0,1]
    base=pair.ordinary(net,v.float(),y)
    net.double()
    seen={}
    logs=[]
    diff=-1
    for n in (range(24,5,-1) if reverse else range(6,25)):
        if n==6:
            assert torch.equal(pair.ordinary(net,v,y),pair.decisions(pair.flow(net,v)[0],y)[0])
        x,truth=pair.cues(n,labels)
        assert torch.equal(y,truth)
        a,mu,_=pair.flow(net,x)
        b,h=channel(net,v,torch.full((12,36),float(n),dtype=v.dtype))
        answer,delta=pair.decisions(a,truth)
        out,margin=project(b,y,n)
        assert (mu-h).abs().max()<1.e-9 and (a[:,:,:6]-b).abs().max()<1.e-8
        assert (delta-margin).abs().max()<1.e-8 and torch.equal(out,answer)
        if n==6:
            diff=int((base!=out).sum())
        seen[n]=out[:,order]
        logs.append(record(tag,n,0,seen[n]))
    assert 0<=diff<=108
    fail=next((n for n in range(7,25) if not torch.equal(seen[n],y[:,order])),0)
    return seen,logs,fail,diff


def intervention(net,tag,n,seen,reverse):
    assert 7<=n<=24
    v,y=pair.cues(6,pair.histories(6))
    # zero and all columns anchor the n and 6 endpoints.
    idx=[0,4095]
    for t in range(12):
        idx.extend([1<<t,4095^(1<<t)])
    cols=torch.arange(12)[:,None]
    widths=torch.where(((torch.tensor(idx)[None,:]>>cols)&1)==1,6.,float(n)).double()
    choices=torch.full((3,36,len(idx)),-10,dtype=torch.long)
    rank=torch.arange(36*len(idx))
    if reverse:
        rank=rank.flip(0)
    for batch in rank.split(144):
        items,mask=batch%36,batch//36
        z,_=channel(net,v[:,items],widths[:,mask])
        pick,_=project(z,y[:,items],n)
        choices[:,items,mask]=pick
    assert choices.min()>=-1 and choices.max()<=5
    assert torch.equal(choices[:,:,0],seen[n])
    assert torch.equal(choices[:,:,1],seen[6])
    for k in range(2,len(idx)):
        # An intervention causally downstream of the read cannot alter it.
        for j in range(2):
            stop=(1<<(4*j+4))-1
            if not idx[k]&stop:
                assert torch.equal(choices[j,:,k],seen[n][j])
            if idx[k]&stop==stop:
                assert torch.equal(choices[j,:,k],seen[6][j])
    return [record(tag,n,m,choices[:,:,k]) for k,m in enumerate(idx) if k>1]


@torch.no_grad()
def run(d,reverse,write):
    guard(d)
    fits=list(confirmed(d))
    assert len(fits)==24
    whole,receipts,ordinary,masks=[],[],[],[]
    for i,a in (PLANS[::-1] if reverse else PLANS):
        guard(d)
        net=fit.read(d,i,a)
        tag=dict(seed=i,arm=a)
        hashes,p=panel(net,tag,reverse)
        whole+=p
        seen,logs,nstar,diff=full(net,tag,reverse)
        ordinary+=logs
        receipts.append(dict(**hashes,nstar=nstar,delta32=diff))
        for n in sorted({12,nstar}-{0},reverse=reverse):
            masks+=intervention(net,tag,n,seen,reverse)
        print(i,a,"recorded",round(time.monotonic()-START,3),flush=True)
    for key,data in (("fits",fits),("panel",whole),("receipts",receipts),
                     ("ordinary",ordinary),("intervention",masks)):
        def order(r):
            return tuple(r.get(k,0) for k in ("seed","arm","n","j","mask"))
        table("mid_"+key,sorted(data,key=order),write)
    guard(d)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    previous.setup()
    run(fit.root(args.work),args.reverse,args.write)
