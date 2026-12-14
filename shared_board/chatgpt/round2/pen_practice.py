"""D1 fixed practice. The demonstrated movement, pen, velocity and reply are the only targets."""
import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, Codec, load_json, save_json, Q
from pulse import count
from train import clock, setup, put
from steadier import Steady
from pen_lesson import ACK, T, KINDS, PHRASES, sentence, demonstration, curves
from studio import Studio, TAPS

RUNS = 3200
ND, NC = 56, 32


class Demonstrations:
    def __init__(self,d,c,device):
        assert T==TAPS
        self.earlier = Steady(d,c)
        self.all = np.array([[c.ids(sentence(q,k)) for k in range(len(KINDS))] for q in PHRASES],np.int32)
        self.reply = c.ids(ACK,True)
        self.token = torch.tensor(c.points(),device=device)
        self.paths = curves()
        self.device = device

    def draw(self,seed,j,h=None):
        rng = np.random.default_rng(880049+140131*seed+j)
        k = rng.integers(7,size=ND)
        origin,axes,pos,move,vel,pen = demonstration(rng,self.paths,k)
        # Arbitrary preceding messages. No speech targets on early turns.
        rows = self.earlier.ordinary[rng.integers(len(self.earlier.ordinary),size=(ND,4))].copy()
        more = self.all[rng.integers(len(PHRASES),size=(ND,3)),rng.integers(7,size=(ND,3))]
        rows[:,:3,:Q] = np.where((rng.random((ND,3))<.60)[...,None],more,rows[:,:3,:Q])
        rows[:,-1,:Q] = self.all[rng.integers(len(PHRASES),size=ND),k]
        rows[:,-1,Q:] = self.reply
        # Keep previous abilities in practice. The exact same targets as J1R.
        screen,view,oldpos,oldmove,oldv,oldrows = self.earlier.draw(seed,j+3500,False)
        pick = np.concatenate([rng.choice(np.arange(a,b),n,False) for a,b,n in
                               [(0,32,4),(32,56,7),(56,72,5),(72,84,4),(84,96,7),(96,112,5)]])
        assert len(pick)==NC
        # Repeat the positions in rotation. Every retained old row sees the
        # same view. No signal other than words can select drawing.
        def repeat(x):
            return x[pick][:,np.arange(T)%x.shape[1]]
        origin,axes = (np.concatenate((x,x[:NC])) for x in (origin,axes))
        pos,move,vel = (np.concatenate((x,repeat(y))) for x,y in [(pos,oldpos),(move,oldmove),(vel,oldv)])
        pen = np.concatenate((pen,np.zeros((NC,T),np.float32)))
        rows = np.concatenate((rows,oldrows[pick]))
        # Non-instruction examples include both blank and visible frames.
        select = np.concatenate((np.arange(ND),pick))
        screen = type(screen)(*(x[select] for x in screen))
        mask = np.concatenate((np.zeros((ND,3),bool),view[pick]))
        if h is not None:
            for x in (*screen,mask,origin,axes,pos,move,vel,pen,rows):
                h.update(x.tobytes())
        def ten(x):
            return torch.from_numpy(x).to(self.device,non_blocking=True)
        q = self.token[ten(rows[:,:,:Q]).long()]
        reply = self.token[ten(rows[:,-1,Q:]).long()]
        return (q,screen.raster(mask,self.device),ten(origin),ten(axes),ten(pos),reply), (ten(move),ten(vel),ten(pen))


def losses(prediction,target):
    move,velocity,pen,word = prediction
    go,true,down = target
    # Give similar importance to a typical turn of the pen and a typical
    # approach correction. Smooth L1 limits the influence of distant misses.
    v = F.smooth_l1_loss(velocity,true,beta=.5,reduction="none").mean(-1)
    weight = 1.+1.5*down
    m = F.binary_cross_entropy_with_logits(move,go)
    p = F.binary_cross_entropy_with_logits(pen,down)
    return torch.stack((.24*m,(v*weight).mean(),p,.35*word))


def fit(name,c,batches,device):
    key = "D1_"+name
    if (WORK/(key+".pt")).exists():
        print("Already completed",key)
        return
    seed = int(name[1])
    model = Studio(name[0],c,seed).to(device).train()
    rec = dict(started=clock(),name=name,trainable=count(model),total=sum(p.numel() for p in model.parameters()),
               state=sum(x.numel() for x in model.start(1)),draw=ND,earlier=NC,milestones=[])
    print(rec["started"],key,flush=True)
    h = hashlib.blake2b(digest_size=12)
    groups = {}
    for k,p in model.named_parameters():
        if not p.requires_grad:
            continue
        factor = 4. if k.endswith((".logit_g",".pair",".rest")) else (.30 if ".address." in k else 1.)
        groups.setdefault(factor,[]).append(p)
    opt = torch.optim.AdamW([dict(params=g,scale=i) for i,g in groups.items()],lr=.0018,
                            weight_decay=.005,fused=device=="cuda")
    avg = torch.zeros(4,device=device)
    start = time.perf_counter()
    for j in range(RUNS):
        x, target = batches.draw(seed,j,h)
        rate = .0018*min(1.,(j+1)/120.)*(.08+.46*(1.+math.cos(math.pi*j/RUNS)))
        for g in opt.param_groups:
            g["lr"] = rate*g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = losses(model(*x),target)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.ink.parameters(),2.)
        opt.step()
        avg += loss.detach()
        if (j+1)%400==0:
            m = (avg/400).tolist()
            assert all(math.isfinite(z) for z in m)
            rec.update(ended=clock(),elapsed=round(time.perf_counter()-start,3),updates=j+1,practice=h.hexdigest())
            rec["milestones"].append(dict(update=j+1,losses=[round(z,7) for z in m]))
            avg.zero_()
            if j+1==RUNS:
                put(model,key,rec)
            save_json(WORK/f"{key}_train.json",rec)
            print(clock(),key,j+1,flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Codec(d)
    ds = Demonstrations(d,c,args.device)
    for name in args.runs:
        fit(name,c,ds,args.device)


if __name__=="__main__":
    main()
