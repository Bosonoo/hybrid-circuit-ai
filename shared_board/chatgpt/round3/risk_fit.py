"""R3SAMPLER. Only the predictive targets and their scoring rule change."""
from pathlib import Path
import argparse
import sys
import time
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from risk_cell import create,TAGS,OUT,HOME,FITS,CODE,fingerprint,checksum,store,latent,event,load
from sample_world import practice
from sample_fit import prepare_batch,ROWS,BATCH,UPDATES,GAIN


def fit(tag):
    start=int(time.time())
    seed=int(tag[-1])
    torch.manual_seed(2579+seed)
    net=create(tag)
    parent=checksum(net)
    data=[]
    proofs=[]
    for j in range(ROWS//96):
        d=practice(826201+seed*100+j,96,j%4)
        data.append(prepare_batch(net,d))
        proofs.append(fingerprint(d))
    x,y,z=[torch.cat(rows) for rows in zip(*data,strict=True)]
    initial={k:v.clone() for k,v in net.decision.state_dict().items()}
    g=torch.Generator().manual_seed(401219+seed)
    permutation=torch.randperm(len(x),generator=g)
    order=torch.randint(len(x),(UPDATES,BATCH),generator=g)
    events=event(latent(x),z)
    previous=load(OUT/"R3SAMPLE"/(tag+"_now_fit.json"))
    assert previous["parent"]==parent and previous["practice"]==proofs
    assert previous["data"]==fingerprint((x,y,z))
    assert previous["ordering"]==fingerprint((permutation,order))
    root=HOME/CODE
    root.mkdir(exist_ok=True,parents=True)
    for arm in FITS:
        net.decision.load_state_dict(initial)
        opt=torch.optim.Adam(net.decision.parameters(),lr=.010)
        goal=events[permutation] if arm=="shuffled" else events
        trace=[]
        for i,b in enumerate(order):
            out=net.decision(x[b])
            task=F.binary_cross_entropy_with_logits(out[:,:4],y[b])
            prediction=F.binary_cross_entropy_with_logits(out[:,4:],goal[b])
            loss=task+(0. if arm=="now" else GAIN)*prediction
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.decision.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i%100==99:
                trace.append([task.item(),prediction.item()])
        if arm=="now":
            assert checksum(net)==previous["model"]
        name=tag+"_"+arm
        torch.save(net.decision.state_dict(),root/(name+".pt"))
        store(OUT/CODE/(name+"_fit.json"),dict(tag=tag,arm=arm,started=start,ended=int(time.time()),
             parent=parent,events=fingerprint((events,)),model=checksum(net),practice=proofs,data=fingerprint((x,y,z)),
             ordering=fingerprint((permutation,order)),rows=len(x),scenes=ROWS,
             updates=UPDATES,batch=BATCH,cost=trace))
        print(name,len(x),int(time.time())-start,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in p.parse_args().jobs:
        fit(t)
