"""D1R training. Auxiliary plan targets are available only in this practice program."""
import argparse
import hashlib
import sys
from pathlib import Path
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, Q, Codec, load_json, save_json
from pulse import count
from pen_lesson import (PHRASES, KINDS, ACK, WAIT, T, EXTRA, sentence, curves)
from steadier import Steady
from train import clock, setup, put
from sketch import Sketch

ND, NC, UPDATES = 56, 32, 3200


class Teach:
    def __init__(self,d,c,device):
        self.device = device
        previous = Steady(d,c)
        self.ordinary = previous.ordinary[:,:Q]
        self.cmd = np.concatenate([x.reshape(-1,Q) for x in (previous.single,previous.named,previous.fav,
                                                               previous.look,previous.ask,previous.first,
                                                               previous.corrections)])
        self.request = np.array([[c.ids(sentence(t,k)) for k in range(7)] for t in PHRASES],np.int32)
        reply = c.ids(ACK,True)
        self.table = torch.tensor(c.points(),device=device)
        self.answer = self.table[torch.tensor(reply[:3],device=device)][None].expand(ND,-1,-1)
        assert reply[2]==1
        # Teaching each internal aim directly is the main change from D1.
        # These canonical trajectories are entirely confined to practice.
        clean = np.pad(curves(),((0,0),(WAIT,EXTRA),(0,0)),mode="edge")
        active = (np.arange(T)<T-EXTRA)
        down = active & (np.arange(T)>=WAIT)
        self.signal = np.stack((active,active,down),axis=-1).astype(np.float32)
        self.path = clean.astype(np.float32)
        self.decision = torch.tensor([1.]*ND+[0.]*NC,device=device)[:,None]
        self.rails = torch.tensor(self.signal,device=device)[None].expand(ND,-1,-1)

    def batch(self,j,seed,h):
        rng = np.random.default_rng(118415+seed*148309+j)
        ri = rng.integers
        draw = ri(7,size=ND)
        text = self.request[ri(len(PHRASES),size=ND),draw]
        x = np.concatenate((text,self.cmd[ri(len(self.cmd),size=16)],
                            self.ordinary[ri(len(self.ordinary),size=16)]))
        y = self.path[draw]
        for arr in (x,y,self.signal):
            h.update(arr.tobytes())
        t = lambda x:torch.from_numpy(x).to(self.device,non_blocking=True)
        return self.table[t(x).long()], self.answer, t(y), self.rails, self.decision


def losses(net,batch):
    x,gold,target,rails,decision = batch
    xy,signals,request,word = net.demonstration(x,gold)
    mse = (xy[:ND]-target).square().mean()
    firing = F.binary_cross_entropy_with_logits(signals[:ND],rails)
    use = F.binary_cross_entropy_with_logits(request,decision)
    return torch.stack((4.*mse,firing,use,.25*word))


def train(name,c,ds,device):
    stem = "D1R_"+name
    if (WORK/f"{stem}.pt").exists():
        print(stem,"already complete")
        return
    seed = int(name[1])
    net = Sketch(name[0],c,seed).to(device)
    state = sum(p.numel() for p in net.start(1))
    meta = dict(name=name,started=clock(),updates=0,state=state,trainable=count(net),draw=ND,earlier=NC,
                total=sum(p.numel() for p in net.parameters()),milestones=[])
    print(meta["started"],stem,flush=True)
    by = {}
    for k,p in net.ink.named_parameters():
        rate = 4. if k.endswith((".pair",".rest",".logit_g")) else 1.
        by.setdefault(rate,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in by.items()],lr=.0023,
                            weight_decay=.002,fused=device=="cuda")
    h = hashlib.blake2b(digest_size=12)
    avg = torch.zeros(4,device=device)
    start = time.perf_counter()
    for j in range(UPDATES):
        batch = ds.batch(j,seed,h)
        rate = .0023*min(1.,(j+1)/100.)*(.05+.475*(1.+math.cos(math.pi*j/UPDATES)))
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
            meta["milestones"].append(dict(update=j+1,losses=[round(z,8) for z in m]))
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
    ds = Teach(d,c,args.device)
    for name in args.names:
        train(name,c,ds,args.device)
