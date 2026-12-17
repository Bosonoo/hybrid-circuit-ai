"""R3FIND. Which choice would have led to a successful visit?"""
from pathlib import Path
import argparse
import sys
import time
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from find_cell import (TAGS,FITS,OUT,HOME,CODE,prepare,checksum,fingerprint,embed,
                       evidence,reply_ids,run,pair,axis,store,load)
from find_world import train_scene,ordered

ROWS=1536
BATCH=128
UPDATES=1500


def alternatives(st,pos,targets,count):
    n=len(pos)
    start=pos[:,None].expand(-1,2,-1).reshape(-1,2)
    end,_,quiet=run(start,pair(st).flatten(0,1),torch.ones(2*n,dtype=torch.bool))
    distance=(end.view(n,2,1,2)-targets[:,None]).norm(dim=-1)
    reach=(distance<1.)&quiet.view(n,2,1).eq(0)
    # Asking must preserve the means to respond either way. The teacher
    # can answer using the axis of greatest separation.
    both=(count==2)&reach.any(1).all(1)&axis(pair(st)).eq(axis(targets))
    good=torch.stack((count==0,both,(count==1)&reach[:,0,0],(count==1)&reach[:,1,0]),1)
    inputs=[evidence(st,torch.full_like(count,-1))]
    scores=[good]
    words=reply_ids(st)
    for i in range(2):
        after=(end.view(n,2,2)-ordered(targets)[:,i,None]).norm(dim=-1)<1.
        result=torch.cat((torch.zeros_like(after),after&quiet.view(n,2).eq(0)),1)
        inputs.append(evidence(st,words[:,i])[both])
        scores.append(result[both])
    return torch.cat(inputs),torch.cat(scores).float()


@torch.no_grad()
def examples(net,seed):
    data=[]
    proof=[]
    for j in range(ROWS//96):
        d=train_scene(982019+seed*100+j,96)
        proof.append(fingerprint(d))
        sample,pixels,hand,xy,count=d
        st=net.initial(96)
        st=st._replace(intent=embed(net,sample),permission=torch.ones(96))
        st,_=net.search(st,pixels)
        data.append(alternatives(st,hand,xy,count))
    return (*[torch.cat(q) for q in zip(*data,strict=True)],proof)


def fit(tag):
    start=int(time.time())
    seed=int(tag[-1])
    torch.manual_seed(70777+seed)
    net=prepare(tag)
    decision=net.decision
    initial={k:v.clone() for k,v in decision.state_dict().items()}
    parent=checksum(net)
    x,y,proof=examples(net,seed)
    n=len(y)
    g=torch.Generator().manual_seed(805213+seed)
    lucky=torch.randint(4,(n,),generator=g)
    shuffled=y.gather(1,torch.rand(n,4,generator=g).argsort(1))
    order=torch.randint(n,(UPDATES,BATCH),generator=g)
    path=HOME/CODE
    path.mkdir(exist_ok=True,parents=True)
    for mode in FITS:
        decision.load_state_dict(initial)
        opt=torch.optim.Adam(decision.parameters(),lr=.012)
        cost=[]
        for i,b in enumerate(order):
            logits=decision(x[b])
            reward=(shuffled if mode=="sham" else y)[b]
            if mode=="single":
                a=lucky[b,None]
                logits=logits.gather(1,a)
                reward=reward.gather(1,a)
            loss=F.binary_cross_entropy_with_logits(logits,reward)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decision.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i%100==99:
                cost.append(loss.item())
        name=tag+"_"+mode
        torch.save(decision.state_dict(),path/(name+".pt"))
        store(OUT/CODE/(name+"_fit.json"),dict(tag=tag,mode=mode,started=start,ended=int(time.time()),
              parent=parent,model=checksum(net),practice=proof,evidence=fingerprint((x,y)),
              draws=fingerprint((order,lucky,shuffled)),loss=cost,updates=UPDATES,batch=BATCH,
              potential=y.sum(0).int().tolist(),visits=ROWS,rows=n,choices=n if mode=="single" else 4*n))
        print(name,n,int(time.time())-start,flush=True)


def trained(tag,mode="all"):
    net=prepare(tag)
    attach(net,tag,mode)
    return net


def attach(net,tag,mode):
    name=tag+"_"+mode
    net.decision.load_state_dict(torch.load(HOME/CODE/(name+".pt"),map_location="cpu",weights_only=True))
    assert checksum(net)==load(OUT/CODE/(name+"_fit.json"))["model"]
    net.eval().requires_grad_(False)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for job in p.parse_args().jobs:
        fit(job)
