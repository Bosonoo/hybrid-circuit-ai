"""The released Y8 world, including the day and dark renderers."""
import os
from pathlib import Path
import sys
import argparse
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import release
import contract as io
import checkpoint as ck
from companion import Circuit
import runtime


def bench_modules():
    if str(release.BENCH) not in sys.path:
        sys.path.append(str(release.BENCH))
    import vision_eye as eye
    import vision_eye_dark as dark
    return eye,dark


class Policy:
    def __init__(self,net,dev,n):
        self.net=net
        self.dev=dev
        self.state=net.initial(n)
        self.raw=torch.zeros(n,device=dev)
        self.moves=torch.zeros(n,device=dev)
        self.previous=None

    @torch.no_grad()
    def __call__(self,frames,on,off,worlds):
        # Only the measured body position and grey frame cross this boundary.
        observed=np.stack([w.pos for w in worlds]).astype(np.float32)
        pos=torch.as_tensor(observed,device=self.dev)
        image=torch.as_tensor(frames,device=self.dev)[:,None].expand(-1,3,-1,-1)
        body=io.rest(pos)
        delta=pos-self.previous if self.previous is not None else torch.zeros_like(pos)
        self.previous=pos
        z=torch.zeros_like(delta[:,0])
        obs=io.Observation(image,pos,delta,body.buttons,body.keys,z+.02,z,z==0)
        y,self.state=self.net(obs,self.state)
        request=io.propose(y,body)
        self.raw+=request.buttons.sum(1)+request.keys.sum(1)+request.wheel.abs()
        self.moves+=request.move.float()
        return request.move.cpu().numpy(),request.velocity.double().cpu().numpy(),None


def run(args):
    eye,dark=bench_modules()
    folder=ck.private(args.name)
    folder.mkdir(parents=True,exist_ok=False)
    arm=None
    if args.checkpoint:
        d=ck.read(args.checkpoint)
        ck.initialise(d["config"]["seed"])
        arm=Circuit(d["config"]["seed"]).eval()
        arm.load_state_dict(d["model"])
        arm.core.refresh()
        if args.sensor:
            from achromatic import install
            install(arm,args.sensor)
        arm.to(args.device)
    notes=dict(reference="vision_eye.run_bench",streams=args.n,ticks=args.ticks,seed=args.seed,
               source=ck.source(),sensor=args.sensor,oracle=arm is None,
               fit=ck.reference(ck.locate(args.checkpoint)) if arm else None)
    ck.record(folder/"settings.json",notes)
    for theme in ("day","dark"):
        try:
            eye.World=dark.DarkWorld if theme=="dark" else dark._World
            test=Policy(arm,args.device,args.n) if arm is not None else eye.oracle
            t=time.perf_counter()
            result=eye.run_bench(test,"PF",args.n,args.ticks,args.seed)
            result.update(seconds=time.perf_counter()-t)
            if arm is not None:
                result.update(proposed_moves=int(test.moves.sum()),unavailable_devices=int(test.raw.sum()))
            ck.record(folder/(theme+".json"),result)
            print(theme,result,flush=True)
        finally:
            eye.World=dark._World


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--device",default="cuda")
    p.add_argument("--sensor")
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--n",type=int,default=200)
    p.add_argument("--ticks",type=int,default=1500)
    run(p.parse_args())
