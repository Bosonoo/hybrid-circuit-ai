"""Learn the supervisor's write or hold bit from the current owner's words."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_train import signature,digest,weights,store,assign,count,setup
from spindle_load import prepared
from satchel_run import arm_banks
from crosswire_run import LOCK as ANCHOR,POOL,lock as pin,header,sources
from escrow_cases import SEED,LR,BATCH,STEPS,course,lock,TRIALS
from escrow_cell import sense,pack,License,SIZE,EARLY


def programs():
    return dict(sources(),**{k:digest(Path(__file__).with_name(k+".py")) for k in (
          "escrow_train","escrow_cell","escrow_cases","hinge_pack","hinge_cases","weft_cell","book_scan")})


def config(arm,i,info,pool,proof):
    n=arm_banks(arm)
    return dict(arm=arm,seed=i,n=n,base=info,practice=proof,lock=lock(pool),programs=programs(),
                prior=ANCHOR,pool=POOL,stimuli=SIZE+6,voltages=SIZE,setting=SEED+i,lr=LR,
                extra=SIZE*(SIZE+7)*2+SIZE+1,extra_values=n*6144+SIZE+1,threshold=0.,
                steps=STEPS,clip=1.,batch=BATCH,betas=[.9,.999],early=EARLY,optimizer="Adam")


def init(i):
    setup("cpu",SEED+i)
    net=License()
    opt=torch.optim.Adam(net.parameters(),lr=LR)
    return net,opt


def equals(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equals(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return all(equals(u,v) for u,v in zip(a,b,strict=True))
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    return a==b


def practice(values,cases,i):
    net,opt=init(i)
    def snapshot():
        return deepcopy((net.state_dict(),opt.state_dict()))
    def run(start,end):
        log=[]
        for k in range(start,end):
            opt.zero_grad(set_to_none=True)
            tokens,target=cases[k]
            out,early=net(values,tokens)
            loss=F.binary_cross_entropy_with_logits(out,target)
            loss.backward()
            size=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            log.append(dict(step=k+1,loss=loss.item(),norm=size.item(),
                  correct=int(((out>=0)==target).sum()),early=int(((early>=0)==target).sum())))
        return log
    first=run(0,100)
    p,o=snapshot()
    next_ten=run(100,110)
    live=snapshot()
    net,opt=init(i)
    net.load_state_dict(p)
    opt.load_state_dict(o)
    again=run(100,110)
    assert next_ten==again and equals(live,snapshot())
    history=first+again+run(110,len(cases))
    return net.eval(),history


def data(root,arm,i):
    doc=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    assert doc["header"]==header(root) and doc["items"]==signature(doc["pool"])==POOL
    reader,port,info=prepared(root,arm[4:]+str(i),arm[:4])
    assert pin(reader,doc["pool"])==ANCHOR
    table=sense(reader)
    return reader,port,info,doc["pool"],table


def folder(root,arm,i):
    return root/("v2escrowfit"+arm+str(i))


def train(root,arm,i):
    reader,_,info,pool,table=data(root,arm,i)
    dest=folder(root,arm,i)
    dest.mkdir(exist_ok=True)
    turns,proof=course(pool,i)
    batches=[(pack([reader.tokens(a) for a,_ in group]),torch.tensor([float(g) for _,g in group])) for group in turns]
    cfg=config(arm,i,info,pool,proof)
    meta=dest/"settings.json"
    if not meta.exists():
        store(meta,cfg)
    assert cfg==json.loads(meta.read_bytes())
    result=dest/"result.json"
    path=dest/"license.f32"
    if result.exists():
        rec=json.loads(result.read_bytes())
        assert rec["config"]==signature(cfg) and rec["weight"]==digest(path)
        return
    t=time.monotonic()
    net,history=practice(table,batches,i)
    seconds=time.monotonic()-t
    assert count(net)==cfg["extra"]
    if not path.exists():
        weights(path,net)
    other=License()
    assign(path,other)
    assert equals(net.state_dict(),other.state_dict())
    store(result,dict(config=signature(cfg),weight=digest(path),updates=history,seconds=seconds,reproduced=10))
    print(arm,i,cfg["extra"],history[0],history[-1],round(seconds,2),flush=True)


def load(root,arm,i):
    reader,port,info,pool,table=data(root,arm,i)
    dest=folder(root,arm,i)
    cfg=json.loads((dest/"settings.json").read_bytes())
    rec=json.loads((dest/"result.json").read_bytes())
    assert cfg==config(arm,i,info,pool,cfg["practice"]) and rec["config"]==signature(cfg)
    assert rec["weight"]==digest(dest/"license.f32") and rec["reproduced"]==10
    net=License()
    assign(dest/"license.f32",net)
    return reader,port,pool,table,net.eval(),cfg,rec


def parse():
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=TRIALS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    return vars(cli.parse_args())


if __name__=="__main__":
    train(**parse())
