"""P1R practice. Gradually increase the number of interchanges from zero to six."""
import sys
from pathlib import Path
import argparse
import hashlib
import math
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Codec,load_json,save_json,WORK
from places import Script,START,exchange,answer
from places_fit import Mix,objective
from links import start_links
from pulse import count
from train import setup,put,clock

STEPS = 6000


class Course(Script):
    def practice(self,seed,j,n=30):
        rng = np.random.default_rng([1488,seed,j])
        r = np.arange(n)
        state = START[rng.permutation(np.arange(n)%5)]
        ix = lambda k:rng.integers(k,size=n)
        order = rng.random((n,3)).argsort(1)
        x = np.empty((n,15,16),np.int32)
        y = np.empty_like(x)
        y[:] = self.ack
        for i in range(3):
            who = order[:,i]
            x[:,i] = self.tells[ix(len(self.tells)),who,state[r,who]]
        quota = np.zeros(n,int)
        if 1000<=j<1800:
            quota[:] = 1
        if 1800<=j<2600:
            quota[:] = 2
        if j>=2600:
            quota[:] = 1+ix(6)
            quota[:n//2] = 6
        # First event early, last slot always a query. Some delayed questions.
        ranks = rng.random((n,11))
        ranks[:,0] = -1.
        ranks = ranks.argsort(1).argsort(1)
        ranks[:n//3] = np.arange(11)
        ranks[n//3:n//2] = [0,6,1,7,2,8,3,9,4,10,5]
        change = np.pad(ranks<quota[:,None],((0,0),(0,1)))
        assert (change.sum(1)==quota).all()
        for i in range(12):
            g,p,d,k = ix(2),ix(6),ix(2),ix(3)
            event = self.acts[g,ix(self.acts.shape[1]),p]
            prompt = self.asks[d,ix(self.asks.shape[1]),k]
            mask = change[:,i,None]
            x[:,i+3] = np.where(mask,event,prompt)
            state = np.where(mask,exchange(state,g,p),state)
            y[:,i+3] = np.where(mask,self.ack,self.responses[d,answer(state,d,k)])
        return np.concatenate((x,y),axis=2)


def mixed(d,c,device):
    mix = Mix(d,c,device)
    mix.new = Course(c)
    assert len(c.pool)==len(mix.wires)
    return mix


def train(name,c,mix,device):
    seed = int(name[1])
    key = f"P1R_{name}"
    if (WORK/(key+".pt")).exists():
        print("Already finished",key)
        return
    net,meta = start_links(name,c,device)
    net.train()
    rec = dict(name=name,started=clock(),params=count(net),updates=0,milestones=[],
               state=sum(v.numel() for v in net.start(1)),base=meta["practice_checksum"])
    print(clock(),name,flush=True)
    groups = {}
    for k,p in net.named_parameters():
        scale = 1.
        if k.startswith(("salience.","control.","address.","current.")):
            scale = 2.4
        elif k.startswith(("wires.","speak.","emit.","choice.")):
            scale = .38
        elif k.startswith(("listen.","focus.","think.","plastic.")):
            scale = .48
        if k.endswith((".pair",".logit_g",".rest")):
            scale *= 5.
        groups.setdefault(scale,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],
                            lr=.0019,weight_decay=.003,fused=device=="cuda")
    h = hashlib.blake2b(digest_size=12)
    avg = torch.zeros(2,device=device)
    start = time.perf_counter()
    for j in range(STEPS):
        rate = .0019*min(1.,(j+1)/90.)*(.08+.46*(1.+math.cos(math.pi*j/STEPS)))
        for g in opt.param_groups:
            g["lr"] = rate*g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = objective(net,*mix.batch(seed,j,h))
        (loss[0]+.36*loss[1]).backward()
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


def check(d,c,device):
    mix = mixed(d,c,device)
    params = {}
    for a in "CG":
        name = a+"1"
        net,meta = start_links(name,c,device)
        params[a] = count(net)
        print(a,count(net),meta["parameters"],sum(v.numel() for v in net.start(1)))
        h = hashlib.blake2b(digest_size=12)
        for j in (0,1000,2200,4500):
            game,replay = mix.batch(1,j,h)
        with torch.no_grad():
            steps = game[:4,:,:16]
            turn = net.hear(steps,save=True)
            state,ctx = net.start(4),[]
            for k in range(15):
                pt = net.hear(steps[:,k:k+1],state,save=True)
                ctx.append(pt.context)
                state = pt.state
            tol = 3.e-3 if device=="cuda" else 2.e-5
            assert torch.allclose(state.bond,turn.state.bond,atol=tol)
            assert torch.allclose(torch.stack(ctx,1).flatten(0,1),turn.context,atol=tol)
        obj = objective(net.train(),game,replay)
        obj.sum().backward()
        for k,p in net.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),k
        for p in (net.control.weight,net.salience.weight,net.current.weight,net.address.weight):
            assert p.grad.abs().max()>0
        print(a,"scan, full gradient and curriculum construction checked",h.hexdigest())
    assert abs(params["C"]/params["G"]-1)<.01


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Codec(d)
    if args.names==["check"]:
        check(d,c,args.device)
    else:
        mix = mixed(d,c,args.device)
        for name in args.names:
            assert name in [a+s for a in "CG" for s in "123"]
            train(name,c,mix,args.device)
