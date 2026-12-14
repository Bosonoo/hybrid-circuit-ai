"""M1. Full demonstrations with timing and pen targets, no component labels or marked nouns."""
from pathlib import Path
from itertools import permutations
import argparse
import math
import sys
import time
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Codec,Q,WORK,load_json,save_json
from pulse import count
from steadier import Steady
from picture import Gallery,TICKS
from picture_book import TRAIN,PROMPTS,COMMENTS,sentence,plan,DURATION
from train import clock,setup,put

ORDERS = list(permutations(range(3)))
UPDATES,ND = 4000,64


class Pictures:
    def __init__(self,d,c,device):
        assert TICKS==DURATION
        self.device = device
        previous = Steady(d,c)
        self.ordinary = previous.ordinary[:,:Q]
        self.cmd = np.concatenate([x.reshape(-1,Q) for x in (previous.single,previous.named,previous.fav,
                                                               previous.look,previous.ask,previous.first,
                                                               previous.corrections)])
        def table(forms):
            return np.array([[c.ids(sentence(p,t,o)) for p in forms for o in ORDERS] for t in TRAIN],np.int32)
        self.prompt,self.comment = table(PROMPTS),table(COMMENTS)
        reply = c.ids("Okay.",True)
        self.table = torch.tensor(c.points(),device=device)
        self.answer = self.table[torch.tensor(reply[:3],device=device)][None].expand(ND,-1,-1)
        assert reply[2]==1
        self.path,self.signal = plan(TRAIN)
        self.decision = torch.tensor([1.]*ND+[0.]*48,device=device)[:,None]
        self.rails = torch.tensor(self.signal,device=device)[None].expand(ND,-1,-1)
        self.path_tensor = torch.tensor(self.path,device=device)

    def batch(self,j,seed,h):
        rng = np.random.default_rng([22675,seed,j])
        ri = rng.integers
        draw = ri(len(TRAIN),size=ND)
        text = self.prompt[draw,ri(self.prompt.shape[1],size=ND)]
        comments = self.comment[ri(len(TRAIN),size=16),ri(self.comment.shape[1],size=16)]
        x = np.concatenate((text,comments,self.cmd[ri(len(self.cmd),size=16)],
                            self.ordinary[ri(len(self.ordinary),size=16)]))
        for arr in (x,draw):
            h.update(arr.tobytes())
        t = lambda x:torch.from_numpy(x).to(self.device,non_blocking=True).long()
        return self.table[t(x)],self.answer,self.path_tensor[t(draw)],self.rails,self.decision


def losses(net,batch):
    x,gold,target,rails,decision = batch
    xy,signals,request,word = net.demonstration(x,gold)
    err = xy[:ND]-target
    mse = err.square().mean()
    speed = torch.diff(err,dim=1).square().mean()
    firing = F.binary_cross_entropy_with_logits(signals[:ND],rails)
    use = F.binary_cross_entropy_with_logits(request,decision)
    return torch.stack((18.*mse,5.*speed,firing,use,.25*word))


def train(name,c,ds,device,prefix="M1",builder=Gallery):
    stem = prefix+"_"+name
    if (WORK/f"{stem}.pt").exists():
        print(stem,"already complete")
        return
    seed = int(name[1])
    net = builder(name[0],c,seed).to(device)
    state = sum(p.numel() for p in net.start(1))
    meta = dict(name=name,started=clock(),updates=0,state=state,trainable=count(net),draw=ND,earlier=48,
                total=sum(p.numel() for p in net.parameters()),milestones=[],
                calibration=float(net.ink.request.item()))
    print(meta["started"],stem,flush=True)
    by = {}
    for k,p in net.ink.named_parameters():
        rate = 4. if k.endswith((".pair",".rest",".logit_g")) else 1.
        by.setdefault(rate,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in by.items()],lr=.0021,
                            weight_decay=.001,fused=device=="cuda")
    h = hashlib.blake2b(digest_size=12)
    for arr in (ds.path,ds.signal):
        h.update(arr.tobytes())
    avg = torch.zeros(5,device=device)
    start = time.perf_counter()
    for j in range(UPDATES):
        batch = ds.batch(j,seed,h)
        rate = .0021*min(1.,(j+1)/120.)*(.01+.495*(1.+math.cos(math.pi*j/UPDATES)))
        for g in opt.param_groups:
            g["lr"] = rate*g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = losses(net,batch)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.ink.parameters(),1.)
        opt.step()
        avg += loss.detach()
        if (j+1)%400==0:
            m = (avg/400).tolist()
            assert all(map(math.isfinite,m))
            meta.update(ended=clock(),updates=j+1,practice=h.hexdigest(),elapsed=round(time.perf_counter()-start,3))
            meta["milestones"].append(dict(update=j+1,losses=[round(z,9) for z in m]))
            avg.zero_()
            if j+1==UPDATES:
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,j+1,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Codec(d)
    ds = Pictures(d,c,args.device)
    for name in args.names:
        assert name in [a+s for a in "CG" for s in "123"]
        train(name,c,ds,args.device)
