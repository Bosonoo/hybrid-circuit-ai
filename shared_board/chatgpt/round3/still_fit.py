"""R3STILL. The contact learns when one candidate is a useful destination."""
from pathlib import Path
import sys
import time
import argparse
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_cell import Watch,TAGS,OUT,HOME,CODE,fingerprint,checksum
from still_world import practice
from mep_fit import store
from mep_exam import load

UPDATES=1600
BATCH=256
WORLDS=8192


@torch.no_grad()
def prepare(net,seed):
    rows=[]
    truth=[]
    for i in range(0,WORLDS,128):
        prev,now,targets=practice(seed+100*i,128)
        first=net.initial(128)
        recent=net.periphery(prev[0],first,"event")[0]
        for st,arm in ((first,"level"),(recent,"event"),(recent,"both")):
            after,seen=net.see(*now,st,arm)
            usable=seen.exists
            # Privileged training label. The centre is supplied by the
            # simulator in practice only. A candidate is good when it
            # would put the cursor within 0.75 of that centre.
            right=(seen.position-targets[:,None]).norm(dim=-1)<=.75
            rows.append(seen.x[usable])
            truth.append(right[usable])
    return torch.cat(rows),torch.cat(truth).float()


def fit(tag):
    t=int(time.time())
    seed=int(tag[-1])
    torch.manual_seed(199213+seed)
    net=Watch(tag[0])
    x,y=prepare(net,seed)
    g=torch.Generator().manual_seed(317791+seed)
    pos=torch.where(y==1)[0]
    neg=torch.where(y==0)[0]
    area=lambda v,count:v[torch.randint(len(v),(UPDATES,count),generator=g)]
    plan=torch.cat((area(pos,64),area(neg,BATCH-64)),1)
    alg=torch.optim.Adam(net.parameters(),lr=.012)
    losses=[]
    for j,row in enumerate(plan):
        alg.zero_grad(set_to_none=True)
        logits=net.sensor(x[row]).squeeze(-1)
        loss=F.binary_cross_entropy_with_logits(logits,y[row])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        alg.step()
        if (j+1)%100==0:
            losses.append(loss.item())
    path=HOME/CODE
    path.mkdir(exist_ok=True,parents=True)
    torch.save(net.state_dict(),path/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,model=checksum(net),started=t,ended=int(time.time()),
        rows=len(x),positives=len(pos),practice=fingerprint((x,y,plan)),worlds=WORLDS,
        parameters=sum(p.numel() for p in net.parameters()),batch=BATCH,steps=UPDATES,loss=losses))
    print(tag,"fit",len(pos),len(neg),int(time.time())-t,flush=True)


def trained(tag):
    net=Watch(tag[0])
    net.load_state_dict(torch.load(HOME/CODE/(tag+".pt"),weights_only=True,map_location="cpu"))
    assert load(OUT/CODE/(tag+"_fit.json"))["model"]==checksum(net)
    return net.eval().requires_grad_(False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    torch.set_num_threads(1)
    for tag in p.parse_args().jobs:
        fit(tag)
