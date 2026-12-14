"""P1. Fine-tuning Pulse itself. All inputs and replies are ordinary text."""
import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, Q, Codec, load_json, save_json
from places import Script
from speak import restore
from rehearse import Longer
from train import setup, put, clock
from pulse import count

STEPS = 4000


class Mix:
    def __init__(self,d,c,device):
        self.earlier = Longer(d,c)
        self.new = Script(c)
        self.wires = torch.tensor(c.points(),device=device)

    def batch(self,seed,j,h):
        replay = self.earlier.batch(seed,20000+j)
        game = self.new.practice(seed,j)
        h.update(game.tobytes())
        h.update(replay.tobytes())
        def encode(x):
            return self.wires[torch.from_numpy(x).to(self.wires.device,non_blocking=True).long()]
        # Games need no more than six response words including punctuation and end.
        assert not game[:,:,Q+6:].any()
        return encode(game[:,:,:Q+6]),encode(replay)


def objective(net,game,replay):
    # Each individual reply contributes its ordinary negative log likelihood.
    # No role, swap, location, next-state, attention or memory targets.
    fixed = net.physical()
    losses = []
    for rows in (game,replay):
        turn = net.hear(rows[:,:,:Q],weights=fixed)
        gold = rows[:,:,Q:].flatten(0,1)
        lp = net.logprob(turn,gold,fixed)
        losses.append(-(lp*gold[...,0].ne(0)).sum()/len(gold))
    return torch.stack(losses)


def train(name,c,mix,device):
    seed = int(name[1])
    key = "P1_"+name
    if (WORK/(key+".pt")).exists():
        print("Already finished",key)
        return
    net,meta = restore(name,"mixed",c,device,prefix="L1R")
    net.train()
    rec = dict(name=name,started=clock(),params=count(net),updates=0,milestones=[],
               state=sum(v.numel() for v in net.start(1)),base=meta["practice_checksum"])
    print(clock(),name,flush=True)
    groups = {}
    for k,p in net.named_parameters():
        rate = 5. if k.endswith((".pair",".logit_g",".rest")) else 1.
        if k.startswith(("wires.","speak.","emit.","choice.")):
            rate *= .4
        groups.setdefault(rate,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],
                            lr=.0018, weight_decay=.005, fused=device=="cuda")
    h = hashlib.blake2b(digest_size=12)
    avg = torch.zeros(2,device=device)
    start = time.perf_counter()
    for j in range(STEPS):
        rate = .0018*min(1.,(j+1)/100.)*(.14+.43*(1.+math.cos(math.pi*j/STEPS)))
        for g in opt.param_groups:
            g["lr"] = rate*g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = objective(net,*mix.batch(seed,j,h))
        (loss[0]+.28*loss[1]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        avg += loss.detach()
        if (j+1)%400==0:
            ms = (avg/400).tolist()
            assert all(map(math.isfinite,ms))
            avg.zero_()
            rec.update(updates=j+1,practice=h.hexdigest(),elapsed=round(time.perf_counter()-start,3),ended=clock())
            rec["milestones"].append(dict(updates=j+1,game=round(ms[0],6),retention=round(ms[1],6)))
            if j+1==STEPS:
                put(net,key,rec)
            save_json(WORK/(key+"_train.json"),rec)
            print(clock(),key,j+1,flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Codec(d)
    mix = Mix(d,c,args.device)
    for name in args.names:
        assert name in [a+s for a in "CG" for s in "123"]
        train(name,c,mix,args.device)


if __name__=="__main__":
    main()
