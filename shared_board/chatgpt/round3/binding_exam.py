"""R3BIND. Retrain every 32-channel interface with the same practice columns."""
from pathlib import Path
import sys
import time
import argparse
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from binding_world import conditions,data,visual,CODE,TAGS
from binding_cell import ARMS,taps,store_view,Reader
from gesture_train import HOME,OUT,checksum
from gesture_world import fingerprint
from mep_fit import store

UPDATES=1600
BATCH=128


def practice():
    x,y=data("practice")
    image=visual(x,y)
    return image,x,y


def fit(tag,arm,rows,draw):
    torch.manual_seed(623777+int(tag[-1]))
    net=Reader(tag[0])
    image,x,y=rows
    state=store_view(image,arm)
    v,candidates,live=taps(state,x,arm)
    # Practice always has exactly two viable candidates per cue.
    # Drop only the inactive ones, whose logits are fixed at -10000.
    assert live.sum(-1).eq(2).all()
    v=v[live].reshape(-1,2,9)
    target=candidates[live].reshape(-1,2).eq(y.flatten()[:,None])
    assert target.sum(1).eq(1).all()
    goal=target.long().argmax(1)
    opt=torch.optim.Adam(net.parameters(),lr=.01)
    loss=[]
    for i,b in enumerate(draw):
        opt.zero_grad(set_to_none=True)
        z=net.sense(v[b]).squeeze(-1)
        objective=F.cross_entropy(z,goal[b])
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%100==0:
            loss.append(objective.item())
    net.eval().requires_grad_(False)
    path=HOME/CODE
    path.mkdir(exist_ok=True,parents=True)
    torch.save(net.state_dict(),path/(tag+"_"+arm+".pt"))
    return net,dict(losses=loss,model=checksum(net),channels=state.size(1),parameters=1313)


@torch.inference_mode()
def predict(net,arm,x,y):
    image=visual(x,y)
    state=store_view(image,arm)
    other=state[torch.arange(len(state))^1]
    shared=state.eq(other).all(-1)
    features,label,valid=taps(state,x,arm)
    outputs=torch.cat([net(a,b) for a,b in zip(features.split(256),valid.split(256),strict=True)])
    choice=outputs.argmax(-1)
    pred=label.gather(-1,choice[...,None]).squeeze(-1)
    assert torch.equal(x,x[torch.arange(len(state))^1])
    # A second query always reads the same unchanged field.
    assert torch.equal(state,store_view(image,arm))
    return dict(storage=fingerprint((state,)),same=int(shared.sum()//2),pred=pred.tolist())


def examine(tag):
    started=int(time.time())
    r=torch.Generator().manual_seed(98681+int(tag[-1]))
    rows=practice()
    plan=torch.randint(rows[1].numel(),(UPDATES,BATCH),generator=r)
    cases={(k,s):data(k,s) for k,s in conditions()}
    arms={}
    for arm in ARMS:
        net,proof=fit(tag,arm,rows,plan)
        results=[dict(style=k,salt=s,**predict(net,arm,x,y)) for (k,s),(x,y) in cases.items()]
        assert checksum(net)==proof["model"]
        arms[arm]=dict(**proof,tests=results)
        print(tag,arm,int(time.time())-started,flush=True)
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,started=started,ended=int(time.time()),
            images=len(rows[1]),exposures=rows[1].numel(),batch=BATCH,updates=UPDATES,
            schedule=fingerprint((*rows,plan)),arms=arms))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        examine(tag)
