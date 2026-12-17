"""R3STILLR. Repeat the original candidate labels across two local sensors."""
from pathlib import Path
import argparse
import sys
import time
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rim_cell import CODE,Watch,Surface,TAGS,OUT,HOME,LEARN,checksum,fingerprint
from rim_world import practice
from still_fit import UPDATES,BATCH,WORLDS,trained as previous
from mep_fit import store
from mep_exam import load


@torch.no_grad()
def prepare(net,seed):
    xx,yy=[],[]
    for j in range(0,WORLDS,128):
        prev,now,targets=practice(seed+100*j,128)
        first=net.initial(128)
        recent=net.periphery(prev[0],first,"event")[0]
        for st,arm in ((first,"level"),(recent,"event"),(recent,"both")):
            _,seen=net.see(*now,st,arm)
            usable=seen.exists
            right=(seen.position-targets[:,None]).norm(dim=-1)<=.75
            xx.append(seen.x[usable])
            yy.append(right[usable])
    return torch.cat(xx),torch.cat(yy).float()


def make(tag,mode):
    return (Watch if mode=="practice" else Surface)(tag[0])


def fit(tag,mode):
    t0=int(time.time())
    seed=int(tag[-1])
    torch.manual_seed(199213+seed)
    net=make(tag,mode)
    x,y=prepare(net,seed)
    g=torch.Generator().manual_seed(317791+seed)
    pos=torch.where(y==1)[0]
    neg=torch.where(y==0)[0]
    area=lambda v,n:v[torch.randint(len(v),(UPDATES,n),generator=g)]
    plan=torch.cat((area(pos,64),area(neg,BATCH-64)),1)
    opt=torch.optim.Adam(net.parameters(),lr=.012)
    losses=[]
    for i,row in enumerate(plan):
        opt.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(net.sensor(x[row]).squeeze(-1),y[row])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%100==0:
            losses.append(loss.item())
    root=HOME/CODE
    root.mkdir(exist_ok=True,parents=True)
    key=tag+"_"+mode
    torch.save(net.state_dict(),root/(key+".pt"))
    store(OUT/CODE/(key+"_fit.json"),dict(tag=tag,model=checksum(net),arm=mode,started=t0,ended=int(time.time()),
        rows=len(x),positives=len(pos),practice=fingerprint((x,y,plan)),worlds=WORLDS,
        parameters=sum(p.numel() for p in net.parameters()),batch=BATCH,steps=UPDATES,loss=losses))
    print(key,len(x),len(pos),int(time.time())-t0,flush=True)


def trained(tag,arm):
    if arm=="previous":
        return previous(tag)
    mode="edges" if arm=="retry" else arm
    net=make(tag,mode)
    key=tag+"_"+mode
    net.load_state_dict(torch.load(HOME/CODE/(key+".pt"),map_location="cpu",weights_only=True))
    assert checksum(net)==load(OUT/CODE/(key+"_fit.json"))["model"]
    return net.requires_grad_(False).eval()


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for job in p.parse_args().jobs:
        for mode in LEARN:
            fit(job,mode)
