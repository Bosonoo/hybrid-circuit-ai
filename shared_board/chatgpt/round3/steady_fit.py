"""R3DC. Same updates and whole-course draw as R3FLOOD."""
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_fit import (TICKS,UD,BATCH,course,Updates,checksum,HOME,OUT,save,
                       TRAIN,LIMIT,LENGTH,practice)
from steady_cell import Steady,CODE,TAGS,size,objective


def check(dev):
    torch.manual_seed(45671)
    rgb,y,valid=[t.to(dev) for t in practice(516,16)]
    counts=[]
    for f in "CG":
        net=Steady(f,"S").to(dev)
        counts.append(size(net))
        for mode in "SA":
            net.rule=mode
            net.zero_grad(set_to_none=True)
            logits=net(rgb,TICKS)
            loss,_=objective(logits,y,valid)
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(
                p.grad).all() for p in net.parameters())
            with torch.no_grad():
                opt=net.opto(rgb)
                for i in range(10):
                    a,b=[torch.rand_like(opt[0]) for j in range(2)]
                    da=(a-b).abs().max()
                    db=(net.step(opt,a)-net.step(opt,b)).abs().max()
                    assert db<=.946*da+1.e-6
    assert max(counts)<min(counts)*1.01
    print("sizes, derivatives and contraction",counts,flush=True)


def fit(tag,dev,data):
    seed=int(tag[-1])
    torch.manual_seed(785455+seed)
    model=Steady(*tag[:2]).to(dev)
    prev=checksum(model)
    inputs,order,stamp=data
    next_batch=lambda j:tuple(v.index_select(0,j) for v in inputs)
    start=int(time.time())
    run=Updates(model,next_batch(order[0]),dev)
    curve=[]
    stats=[]
    for i,b in enumerate(order.unbind(),1):
        stats.append(run(next_batch(b)))
        if i==1 or i%100==0:
            s=torch.stack(stats)
            assert torch.isfinite(s).all()
            loss,accuracy,grad=s.mean(0).tolist()
            curve.append(dict(step=i,n=len(stats),loss=loss,accuracy=accuracy,grad=grad))
            stats.clear()
            if i==1 or i%500==0:
                print(tag,i,round(loss,5),round(accuracy,5),int(time.time())-start,flush=True)
    folder=HOME/CODE
    folder.mkdir(exist_ok=True,parents=True)
    model=model.cpu().eval().requires_grad_(False)
    stamp2=checksum(model)
    assert stamp2!=prev
    torch.save(model.state_dict(),folder/(tag+".pt"))
    save(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,seed=seed,steps=UD,batch=BATCH,
            practice=stamp,parameters=size(model),examples=TRAIN,initial=prev,model=stamp2,
            curve=curve,ticks=TICKS,extent=LENGTH,max_target=LIMIT,started=start,ended=int(time.time())))
    return model.to(dev)


if __name__=="__main__":
    torch.set_num_threads(1)
    check("cpu")
