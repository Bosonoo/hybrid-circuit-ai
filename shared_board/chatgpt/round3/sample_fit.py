"""R3SAMPLE. Actual motor consequences and a second target from future light."""
from pathlib import Path
import argparse
import sys
import time
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sample_cell import (create,TAGS,OUT,HOME,FITS,LOOKS,CODE,fingerprint,embed,checksum,store,
                         measurements,latent)
from sample_world import practice
from find_fit import alternatives

ROWS=2304
BATCH=256
UPDATES=2200
GAIN=.30


@torch.no_grad()
def prepare_batch(net,d):
    sample,frame,hand,points,count=d
    n=len(frame)
    base=net.initial(n)._replace(intent=embed(net,sample),permission=torch.ones(n))
    st=net.orient(base,frame,"forward")
    data=[]
    for _ in range(LOOKS):
        st,*_=net.glance(st,frame)
        x,reward=alternatives(st,hand,points,count)
        present=reward[:n,1].nonzero().flatten()
        source=torch.cat((torch.arange(n),present,present))
        x=torch.cat((x,measurements(net,st)[source]),1)
        data.append((x,reward,source))
    # Future internal observations, with fixed eye and propagation.
    # Detached from decision training. Only a training loss sees them.
    future=latent(data[-1][0][:n])
    return tuple(torch.cat(rows) for rows in zip(*[(x,y,future[i]) for x,y,i in data],strict=True))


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
    root=HOME/CODE
    root.mkdir(exist_ok=True,parents=True)
    for arm in FITS:
        net.decision.load_state_dict(initial)
        opt=torch.optim.Adam(net.decision.parameters(),lr=.010)
        goal=z[permutation] if arm=="shuffled" else z
        trace=[]
        for i,b in enumerate(order):
            out=net.decision(x[b])
            task=F.binary_cross_entropy_with_logits(out[:,:4],y[b])
            prediction=(out[:,4:].tanh()-goal[b]).square().mean()
            loss=task+(0. if arm=="now" else GAIN)*prediction
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.decision.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i%100==99:
                trace.append([task.item(),prediction.item()])
        name=tag+"_"+arm
        torch.save(net.decision.state_dict(),root/(name+".pt"))
        store(OUT/CODE/(name+"_fit.json"),dict(tag=tag,arm=arm,started=start,ended=int(time.time()),
             parent=parent,model=checksum(net),practice=proofs,data=fingerprint((x,y,z)),
             ordering=fingerprint((permutation,order)),rows=len(x),scenes=ROWS,
             updates=UPDATES,batch=BATCH,cost=trace))
        print(name,len(x),int(time.time())-start,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in p.parse_args().jobs:
        fit(t)
