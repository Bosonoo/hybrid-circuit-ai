"""J2R. Same hand and pressure units. Practice includes pauses and earlier commands."""
from pathlib import Path
import argparse
import hashlib
import sys
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contact_fit import Examples,setup,check,WORK,load_json,Spoken,fit,unpack,endpoint,load
from pressure_course import Wider,BATCH,REPLAY,TICKS

STEPS = 9600
TAG = "J2R"


class Rehearsal(Examples):
    def __init__(self,d,c,device):
        self.device = device
        self.course = Wider(d,c)
        self.table = torch.as_tensor(c.points(),device=device)

    def sample(self,j,seed,h):
        base = super().sample(j,seed,h)
        old = self.course.old(j,seed)
        h.update(old.tobytes())
        x = self.table[torch.as_tensor(old,device=self.device).long()]
        return base+(x[:,None],)


def objective(net,sample):
    q,rgb,shown,xy,active,v,contact,old = sample
    # Use the same batch shape as original motor training. A separate
    # pass through these exact same parameters for the 24 older prompts
    # avoids numerical changes from a differently sized matrix product.
    drive,pen,move,velocity,level = unpack(net,q,rgb,shown,xy)[:5]
    wt = 1.+2./(1.+v.square().sum(-1))
    dist = (velocity-v).square().mean(-1)
    loc = endpoint(drive,rgb,xy,active)
    dark = (~shown).float()
    aim = F.binary_cross_entropy_with_logits(move,active,reduction="none")
    hit = ((1.+4.*dark)*aim).mean()
    loss = F.binary_cross_entropy_with_logits(3.*pen,contact,reduction="none")
    press = (loss*(1.+16.*contact+4.*dark)).mean()
    speed = (dist*wt).mean()/36.
    # Each of the 24 earlier prompts gets a copy of one scene and its poses.
    # Keep the existing word-to-hand drive and first 72 pressure signals.
    # No action label for these rows. The parent computation runs inside
    # the same network in unpack. There is no other responding network.
    pred = unpack(net,old,rgb[:REPLAY],shown[:REPLAY],xy[:REPLAY])
    proposal,prior = pred[5],pred[-1]
    delta = proposal-prior.influence
    changed = pred[1]-prior.program[:,:TICKS,4]
    keep = delta.square().mean()+.2*F.smooth_l1_loss(changed,torch.zeros_like(changed))
    return 1.45*loc+.75*hit+10.*speed+3.*press+.08*level.mean()+.8*keep


def inspect(ex,c,device,source):
    # Original gradient and online tests plus independent rehearsal checks.
    class Earlier:
        def sample(self,*args):
            return ex.sample(*args)[:-1]
    check(Earlier(),c,device,source)
    for seed in (1,2,3):
        for j in (0,1,2399,3800,9599):
            a,b = hashlib.blake2b(),hashlib.blake2b()
            sample = ex.sample(j,seed,a)
            second = ex.sample(j,seed,b)
            assert a.digest()==b.digest() and all(torch.equal(u,v) for u,v in zip(sample,second))
            assert sample[-1].shape==(REPLAY,*sample[0].shape[1:])
    for family in "CG":
        net,_ = load(family+"1",c,device,source,True)
        net.train()
        for j in (0,1):
            batch = ex.sample(j,1,hashlib.blake2b())
            q,rgb,shown,xy = batch[:4]
            net.zero_grad(set_to_none=True)
            z = objective(net,batch)
            assert z.isfinite()
            z.backward()
            for name,p in net.named_parameters():
                if name.startswith("pressure."):
                    assert p.grad.isfinite().all() and p.grad.abs().max()>0
                else:
                    assert p.grad is None
            with torch.inference_mode():
                one = unpack(net,q,rgb,shown,xy)
                before = objective(net,batch)
                aux = unpack(net,batch[-1],rgb[:REPLAY],shown[:REPLAY],xy[:REPLAY])
                assert len(aux[0])==REPLAY and all(torch.isfinite(t).all() for t in aux[:7])
                again = unpack(net,q,rgb,shown,xy)
                for a,b in zip(one[:7],again[:7]):
                    assert torch.equal(a,b)
                assert torch.equal(before,objective(net,batch))
    print("Rehearsal, repeated samples and full gradients checked",ex.course.sizes)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--source",choices=("Z1R",),default="Z1R")
    ap.add_argument("--device",default="cuda")
    opt = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    setup(opt.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ex = Rehearsal(d,c,opt.device)
    if opt.names==["check"]:
        inspect(ex,c,opt.device,opt.source)
    else:
        for name in opt.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,ex,opt.device,opt.source,TAG,STEPS,rate=.0019,purpose=objective)
