"""R3PONDERR. Matched contacts fitted on counterfactual timers and image effects."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ponder_cell import (core,checksum,traces,replay,OUT,HOME,TICKS,
                         EVENTS,fingerprint)
from ponder_world import make,FIT
from mep_fit import store,size
from mep_exam import load

from ponder_fit import BODIES,UPDATES,BATCH,source as prior
from decide_cell import CODE,ARMS,Decisive,future,proposal


def source(body):
    (x,prices,target,_,order,one),meta=prior(body)
    seed=int(body[-1])
    v=make(713127+seed,"practice",FIT)
    assert v.proof()==meta["input"]
    old=load(OUT/"R3PONDER"/(body[0]+"P"+body[-1]+"_fit.json"))
    for key in ("order","body","measured","input"):
        assert meta[key]==old["practice"][key]
    shape=(FIT,len(EVENTS),TICKS)
    alt=v.key[:,:,None,:].expand(-1,-1,TICKS,-1).flatten(0,2)
    assert (alt==target[:,None]).any(-1).all()
    latent=future(x.unflatten(0,shape)).flatten(0,2)
    meta.update(effects=fingerprint((alt,latent)))
    return (x,prices,target,alt,latent,order),meta


def fit(tag,data,meta,dev):
    t0=int(time.time())
    f,arm,s=tag
    torch.manual_seed(861931+int(s))
    net=Decisive(f,arm).to(dev)
    before=checksum(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001,fused=dev=="cuda")
    x,prices,target,alt,latent,order=data
    bins=[]
    losslog=[]
    start=time.perf_counter()
    for i,idx in enumerate(order,1):
        opt.zero_grad(set_to_none=True)
        loss,parts=net.loss(x[idx],prices[idx],target[idx],alt[idx],latent[idx])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        losslog.append(torch.cat((loss.detach()[None],norm[None],parts)))
        if i==1 or i%100==0:
            vals=torch.stack(losslog)
            assert torch.isfinite(vals).all()
            names=("loss","grad","prices","forecast","projection")
            bins.append(dict(step=i,updates=len(losslog),**dict(zip(names,vals.mean(0).tolist()))))
            losslog=[]
    seconds=time.perf_counter()-start
    after=checksum(net)
    assert before!=after and sum(r["updates"] for r in bins)==UPDATES
    folder=HOME/CODE
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(net.cpu().state_dict(),folder/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,seed=int(s),practice=meta,updates=UPDATES,
            histories=FIT,batch=BATCH,initial=before,model=after,rules=proposal(arm),parameters=size(net),curve=bins,
            started=t0,seconds=seconds,ended=int(time.time())))
    print(tag,"fit",round(seconds,2),flush=True)


def trained(tag,dev="cpu"):
    info=load(OUT/CODE/(tag+"_fit.json"))
    a=Decisive(tag[0],tag[1])
    a.load_state_dict(torch.load(HOME/CODE/(tag+".pt"),weights_only=True,map_location="cpu"))
    assert info["model"]==checksum(a) and info["tag"]==tag
    return a.to(dev).eval().requires_grad_(False)


def train(body,dev):
    data,meta=source(body)
    moved=tuple(v.to(dev) for v in data)
    for arm in ARMS:
        fit(body[0]+arm+body[-1],moved,meta,dev)


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=BODIES,default=BODIES)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args()
    for tag in args.jobs:
        train(tag,args.device)


if __name__=="__main__":
    main()
