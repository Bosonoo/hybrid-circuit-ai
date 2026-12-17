"""Teach a contact from action outcomes of competing views at one state."""
from pathlib import Path
import argparse
import sys
import time
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from look_cell import (Reader,TAGS,OUT,HOME,CODE,K,TRAVEL,MINIMUM,FITS,checksum,fingerprint)
from look_world import TRAINED,generate,display
from mep_fit import store
from mep_exam import load
from still_fit import trained as previous

UPDATES=2400
BATCH=256
ROWS=4096


def base(tag):
    net=Reader(tag[0])
    net.sensor.load_state_dict(previous(tag).sensor.state_dict())
    net.sensor.requires_grad_(False)
    return net


@torch.no_grad()
def consequences(net,group):
    # Every alternative shares the same visual history and hand. Each
    # crop is the only independent view in its continuation. Vary that
    # choice only, then let the actual controller finish its motion.
    n=len(group.start)
    st=net.show(net.initial(n),group.samples[:,0])
    frame=display(group.paper,group.start)
    obs,op=net.prepare(st,frame,group.start)
    conf,aim=net.inspect(obs,frame,group.start,op.centre)
    conf=conf*(conf>=MINIMUM)
    future=obs._replace(confidence=conf.flatten(),aim=aim.flatten(0,1))
    pos=group.start.repeat_interleave(K,dim=0)
    for i in range(TRAVEL):
        pos=(pos+net.drive(future,pos)).clamp(1.,126.)
        future=future._replace(confidence=.995*future.confidence)
    error=(pos.view(n,K,2)-group.targets[:,0,None]).norm(dim=-1)
    return op.x,(error<1.).float()


@torch.no_grad()
def prepare(net,seed):
    pairs=[]
    for j in range(ROWS//128):
        group=generate(574609+seed*1000+j,"day" if j%2 else "night",128,test=False)
        pairs.append(consequences(net,group))
    return tuple(torch.cat(v) for v in zip(*pairs,strict=True))


def fit(tag):
    first=int(time.time())
    seed=int(tag[-1])
    torch.manual_seed(273781+seed)
    net=base(tag)
    x,y=prepare(net,seed)
    digest=fingerprint((x,y))
    start={k:v.clone() for k,v in net.gaze.state_dict().items()}
    g=torch.Generator().manual_seed(206567+seed)
    lucky=torch.randint(K,(ROWS,),generator=g)
    src=torch.arange(ROWS)
    unrelated=torch.stack([torch.randperm(K,generator=g) for _ in range(ROWS)])
    batch=torch.randint(ROWS,(UPDATES,BATCH),generator=g)
    slot=torch.randint(K,(UPDATES,BATCH),generator=g)
    root=HOME/CODE
    root.mkdir(exist_ok=True,parents=True)
    for arm in FITS:
        net.gaze.load_state_dict(start)
        opt=torch.optim.Adam(net.gaze.parameters(),lr=.012)
        values=y if arm!="sham" else y.gather(1,unrelated)
        draws=lucky[batch] if arm=="single" else slot
        costs=[]
        for i,(idx,col) in enumerate(zip(batch,draws,strict=True)):
            opt.zero_grad(set_to_none=True)
            z=net.gaze(x[idx,col]).squeeze(-1)
            loss=F.binary_cross_entropy_with_logits(z,values[idx,col])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.gaze.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if (i+1)%100==0:
                costs.append(loss.item())
        name=tag+"_"+arm
        torch.save(net.state_dict(),root/(name+".pt"))
        store(OUT/CODE/(name+"_fit.json"),dict(tag=tag,arm=arm,model=checksum(net),
            started=first,ended=int(time.time()),practice=digest,rows=ROWS,buttons=TRAINED,
            branches=K,effective=ROWS if arm=="single" else ROWS*K,good=int(y.sum()),
            lucky_good=int(y[src,lucky].sum()),practice_draws=fingerprint((values,batch,draws)),
            parameters=sum(p.numel() for p in net.parameters()),batch=BATCH,updates=UPDATES,loss=costs))
        print(name,int(time.time())-first,flush=True)


def trained(tag,arm):
    fit=arm if arm in FITS else "all"
    name=tag+"_"+fit
    net=Reader(tag[0])
    net.load_state_dict(torch.load(HOME/CODE/(name+".pt"),map_location="cpu",weights_only=True))
    assert checksum(net)==load(OUT/CODE/(name+"_fit.json"))["model"]
    return net.requires_grad_(False).eval()


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for job in p.parse_args().jobs:
        fit(job)
