"""R3PONDER. Matched contacts fitted on counterfactual timers and image effects."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ponder_cell import (core,CODE,checksum,traces,replay,Contact,OUT,HOME,TAGS,ARMS,TICKS,
                         EVENTS,fingerprint)
from ponder_world import make,FIT
from mep_fit import store,size
from mep_exam import load

BODIES=tuple(f+"PE"+s for s in "123" for f in "CG")
UPDATES=2200
BATCH=96


@torch.no_grad()
def source(body):
    seed=int(body[-1])
    net=core(body,"all")
    episode=make(713127+seed,"practice",FIT)
    collected=[]
    start=time.perf_counter()
    for i in range(0,FIT,64):
        collected.append(traces(net,episode.take(i,i+64)))
    samples,report=(torch.cat([z[i] for z in collected]) for i in range(2))
    prices=replay(report,episode)[0].flatten(0,2)
    # Only the one continuation drawn by the environment goes to the
    # categorical / single-vector loss, even though both price an action.
    true=episode.key[torch.arange(FIT),:,episode.coin].unsqueeze(-1).expand(-1,-1,TICKS)
    x=samples.flatten(0,2)
    target=true.flatten()
    choices=episode.future
    g=torch.Generator().manual_seed(seed+913733)
    order=torch.randint(len(x),(UPDATES,BATCH),generator=g)
    one=torch.randint(4,(UPDATES,BATCH),generator=g)
    meta=dict(body=checksum(net),input=episode.proof(),order=fingerprint((order,one)),
              measured=fingerprint((x,report,prices,target,choices)),seconds=time.perf_counter()-start)
    return (x,prices,target,choices,order,one),meta


def fit(tag,data,meta,dev):
    t0=int(time.time())
    f,arm,s=tag
    torch.manual_seed(861931+int(s))
    net=Contact(f).to(dev)
    before=checksum(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001,fused=dev=="cuda")
    x,prices,target,choices,order,one=data
    bins=[]
    losslog=[]
    start=time.perf_counter()
    for i,(idx,only) in enumerate(zip(order,one,strict=True),1):
        opt.zero_grad(set_to_none=True)
        effects=choices[idx//(TICKS*len(EVENTS))]
        loss,parts=net.loss(x[idx],prices[idx],target[idx],effects,only,arm)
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
            histories=FIT,batch=BATCH,initial=before,model=after,parameters=size(net),curve=bins,
            started=t0,seconds=seconds,ended=int(time.time())))
    print(tag,"fit",round(seconds,2),flush=True)


def trained(tag,dev="cpu"):
    info=load(OUT/CODE/(tag+"_fit.json"))
    a=Contact(tag[0])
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
