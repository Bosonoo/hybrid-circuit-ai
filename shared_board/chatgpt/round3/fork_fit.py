"""R3FORK. Paired action and refusal practice on identical sampled moments."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fork_world import practice,PRACTICE,Data,digest
from fork_cell import Fork,TAGS,CODE
from mep_fit import size,store,OUT,HOME,checksum

UPDATES=1600
BATCH=128


def check(dev):
    torch.manual_seed(895187)
    tiny=Data(*(z.to(dev) for z in practice(99,n=16)[0]))
    sizes=[]
    for arm in ("CIF","GIC","CPF","GPC"):
        policy=Fork(arm).to(dev)
        sizes.append(size(policy))
        assert torch.equal(policy.lookup(tiny.chars),tiny.index)
        loss,_=policy.objective(tiny,arm[2]=="C")
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
    print("sizes, gradients, full letter read",sizes,flush=True)
    assert max(sizes)/min(sizes)<1.01


def source(seed,dev):
    data,_,_,proof=practice(seed)
    order=torch.randint(len(data.chars),(UPDATES,BATCH),generator=torch.Generator().manual_seed(847629+seed))
    return Data(*(z.to(dev) for z in data)),order.to(dev),proof,digest(order)


def fit(tag,dev,bundle):
    seed=int(tag[-1])
    torch.manual_seed(957599+seed)
    net=Fork(tag[:3]).to(dev)
    before=checksum(net)
    data,order,proof,schedule=bundle
    start=int(time.time())
    first=time.perf_counter()
    optim=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.0001,fused=dev=="cuda")
    curve=[]
    history=[]
    for i,j in enumerate(order.unbind(0),1):
        batch=Data(*(z.index_select(0,j) for z in data))
        optim.zero_grad(set_to_none=True)
        loss,stats=net.objective(batch,tag[2]=="C")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        optim.step()
        history.append(torch.cat((loss.detach()[None],norm[None],stats)))
        if i==1 or i%100==0:
            summary=torch.stack(history)
            assert torch.isfinite(summary).all()
            x,y,u,v,w=summary.mean(0).tolist()
            curve.append(dict(step=i,updates=len(history),loss=x,gradient=y,task=u,relative=v,regret=w))
            history=[]
            if i==1 or i%800==0:
                print(tag,i,round(x,5),int(time.time())-start,flush=True)
    seconds=time.perf_counter()-first
    net=net.cpu()
    after=checksum(net)
    assert before!=after
    dest=HOME/CODE
    dest.mkdir(exist_ok=True,parents=True)
    torch.save(net.state_dict(),dest/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,seed=seed,steps=len(order),examples=len(data.index),
        batch=BATCH,parameters=size(net),initial=before,model=after,started=start,ended=int(time.time()),
        seconds=seconds,practice=proof,schedule=schedule,curve=curve))


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="*",default=[],choices=TAGS)
    cli.add_argument("--device",default="cuda")
    args=cli.parse_args()
    check(args.device)
    saved={}
    for tag in args.jobs:
        seed=int(tag[-1])
        if seed not in saved:
            saved.clear()
            saved[seed]=source(seed,args.device)
        fit(tag,args.device,saved[seed])
