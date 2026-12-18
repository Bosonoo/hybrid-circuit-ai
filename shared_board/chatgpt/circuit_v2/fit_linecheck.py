"""Direct optical diagnostic. Fit on familiar shapes, then evaluate unseen faces."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from fit_mature import parent_check
from fit_scriber import indices
from linecheck import alignment,energy,voltage
from paper_window import Pad
from scriber import brightness
from trainer import now


PRACTICE=18211081
HOLD=18231097
N=4096
M=256
L2=.0001
STEPS=24


def practice(seed,known,n=N):
    g=torch.Generator().manual_seed(PRACTICE+seed)
    ix=torch.randint(2,(n,),generator=g)
    copies=known[ix]
    gain=torch.rand(n,1,1,generator=g)*.6+.7
    offset=(torch.rand(n,1,8,generator=g)-.5)*.08
    amount=torch.rand(n,1,1,generator=g)*.80+.05
    scale=known.std((0,1),correction=0).clamp_min(.01)
    noisy=gain*(copies+amount*scale*torch.randn(n,95,8,generator=g))+offset
    kind=torch.randperm(n,generator=g)%8
    random=torch.rand(n,95,generator=g).argsort(-1)
    cyclic=(torch.arange(95)[None]+torch.randint(1,95,(n,1),generator=g))%95
    index=torch.where((kind==2)[:,None],cyclic,random)
    altered=noisy.gather(1,index[:,:,None].expand(-1,-1,8))
    altered=altered*(kind[:,None,None]!=0)
    valid=kind>=4
    sample=torch.where(valid[:,None,None],noisy,altered)
    return sample,valid


def fit(x,y):
    x=torch.cat((torch.ones_like(x),x),1).double()
    y=y.double()
    w=torch.zeros(2,dtype=torch.float64)
    eye=torch.eye(2,dtype=w.dtype)
    for _ in range(STEPS):
        p=(x @ w).sigmoid()
        grad=x.T @ (p-y)+L2*w
        dd=x.T @ ((p*(1.-p))[:,None]*x)+L2*eye
        w=w-torch.linalg.solve(dd,grad)
    assert torch.isfinite(w).all()
    return w.float()


def variants(seed,pad,net,face):
    order=indices(pad)
    inverse=order.argsort()
    raw=pad.atlas[face,order].reshape(-1,128)
    code=net.compress(brightness(raw))
    g=torch.Generator().manual_seed(HOLD+seed+1009*face)
    perm=torch.rand(M,95,generator=g).argsort(-1)
    # Match the simulator's physical, printable key ordering exactly.
    swap=inverse[(order+7)%95]
    part=order.clone()
    lower=ord("a")-32
    changed=(part>=lower)&(part<lower+26)
    part[changed]=lower+(part[changed]-lower+9)%26
    two=order.clone()
    two[order==lower]=lower+1
    two[order==lower+1]=lower
    return {"real":code[None],"blank":torch.zeros_like(code)[None],
            "shift":code[swap][None],"random":code[perm],
            "partial":code[inverse[part]][None],"two":code[inverse[two]][None]}


def report(signal,coeff):
    p=voltage(signal,coeff)
    return dict(n=len(p),accepted=int((p>=.5).sum()),minimum=float(p.min()),
                maximum=float(p.max()),avg=float(p.mean()),lo=float(signal.min()),hi=float(signal.max()))


def calibration(known,seed):
    x,y=practice(seed,known)
    curves={}
    for name,v in (("alignment",alignment(known,x)),("energy",energy(x))):
        coeff=fit(v,y)
        curves[name]=dict(coefficient=coeff.tolist(),point=float(-coeff[0]/coeff[1]),
                        real=report(v[y],coeff),corrupt=report(v[~y],coeff))
    return curves


@torch.no_grad()
def run(a):
    meta=parent_check(a.checkpoint,"backoff.json")
    assert meta["verified"] and meta["replay"]["passed"]
    net,state=assembly.load(a.checkpoint,"cpu")
    net.eval()
    seed=net.core.seed
    assert seed==meta["seed"] and state["config"]["stage"]=="rehearse_backoff"
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    settings=dict(seed=seed,checkpoint=a.checkpoint,source=meta["sha256"],origin=PRACTICE+seed,
       probe=HOLD+seed,n=N,test=M,l2=L2,steps=STEPS,device="cpu",os_input=False,usd=0)
    ck.record(dest/"settings.json",dict(**settings,at=now(),sources=ck.source()))
    known=net.known_ink
    curves=calibration(known,seed)
    ck.record(dest/"practice.json",dict(**settings,curves=curves))
    # Held cases are constructed only after both fits have been saved.
    pad=Pad("cpu")
    cases={}
    for face in (2,3,4,5):
        for tag,trial in variants(seed,pad,net,face).items():
            truth=tag=="real"
            for method,meter in (("alignment",alignment(known,trial)),("energy",energy(trial))):
                stats=report(meter,torch.tensor(curves[method]["coefficient"]))
                hits=stats["accepted"] if truth else stats["n"]-stats["accepted"]
                cases[f"{method}_{face}_{tag}"]=dict(**stats,case=tag,face=face,method=method,hits=hits,
                        primary=face in (2,3) and tag not in ("partial","two"),pass_line=hits>=.99*len(trial))
    status={k:all(q["pass_line"] for q in cases.values() if q["primary"] and q["method"]==k)
            for k in curves}
    ck.record(dest/"linecheck.json",dict(**settings,curves=curves,cases=cases,status=status))
    print(seed,status,flush=True)
    for f in (2,3,4,5):
        print(f,[(q["case"],q["accepted"],round(q["hi"],4)) for q in cases.values()
             if q["face"]==f and q["method"]=="alignment"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
