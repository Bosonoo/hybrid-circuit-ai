"""Synthetic single-stream latency and optional real-time endurance.

No connection to an OS input surface. A deadline miss is never hidden.
"""
from pathlib import Path
import os
import sys
import time
import argparse

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import checkpoint as ck
import contract as io
from companion import Circuit
from clocked import Grounded
from interleave import transform
from runtime import copy
import world


def load(item,device):
    from buttons import load_weights
    from actuator import ToolVision
    import surface as s
    with torch.serialization.safe_globals([s.Task,s.Stage,ToolVision]):
        d=ck.read(item)
    stage=d["config"]["stage"]
    if stage=="buttons":
        return load_weights(item,device)[0].eval()
    seed=d["config"]["seed"]
    ck.initialise(seed)
    net=(Grounded if stage=="move" else Circuit)(seed)
    net.load_state_dict(d["model"])
    net.core.refresh()
    return net.eval().to(device)


class Single:
    """A host frame goes in and all proposed lines come back."""
    def __init__(self,net,obs,dev):
        self.net=net
        self.device=dev
        self.obs=transform(obs,lambda x:x.to(dev).clone())
        self.state=io.detach(net.initial(1),True)
        self.graph=None
        if dev=="cuda":
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                self.out=self.step()
            self.graph=graph
            copy(self.state,self.net.initial(1))

    def step(self):
        y,after=self.net(self.obs,self.state)
        b=io.Body(self.obs.cursor,self.obs.displacement,self.obs.buttons,self.obs.keys,
                  torch.zeros_like(self.obs.cursor))
        cmd=io.propose(y,b)
        copy(self.state,after)
        return cmd

    def host(self,obs):
        if self.graph is None:
            self.obs=obs
            return self.step()
        for x,y in zip(self.obs,obs):
            x.copy_(y,non_blocking=True)
        self.graph.replay()
        return transform(self.out,lambda x:x.cpu())


def distribution(values):
    a=np.asarray(values)
    return dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),
                p99=float(np.percentile(a,99)),worst=float(np.amax(a)),
                missed=int(np.sum(a>20.)),over40=int(np.sum(a>40.)))


@torch.inference_mode()
def run(args):
    if args.ticks%125:
        raise ValueError("Use a whole number of 125-tick trials")
    model=load(args.checkpoint,args.device)
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(sources=ck.source(),checkpoint=ck.reference(ck.locate(args.checkpoint)),
              ticks=args.ticks,pace=args.pace,device=args.device,seed=args.seed,os_input=False))
    warm=world.make(761111,[world.EMPTY],"cpu","dev")
    body=io.rest(warm.start)
    start_obs=world.picture(warm,warm.kind,body)
    runner=Single(model,start_obs,args.device)
    for i in range(64):
        runner.host(start_obs)
    wall=time.perf_counter()
    rows=[]
    cost=[]
    elapsed=[]
    late=[]
    events=0
    dt=.02
    for j in range(args.ticks//125):
        kind=world.COLD if j==0 else world.LATER
        frame=world.make(args.seed+10*j,[kind],"cpu","dev",j%2,j%4==1)
        # The running state and body are never reset.
        pre=int(frame.appear[0])
        target=frame.target[0,0]
        errors=[]
        moved=0
        for t in range(125):
            boundary=wall+(j*125+t)*dt
            if args.pace:
                wait=boundary-time.perf_counter()
                if wait>0.:
                    time.sleep(wait)
            begin=time.perf_counter()
            observation=world.picture(frame,torch.tensor([t]),body)
            seen=time.perf_counter()
            cmd=runner.host(observation)
            end=time.perf_counter()
            body=io.apply(body,cmd)
            finished=time.perf_counter()
            cost.append((end-seen)*1000.)
            elapsed.append((finished-begin)*1000.)
            if args.pace:
                late.append((finished-boundary)*1000.)
            events+=int(bool(cmd.buttons.any() or cmd.keys.any() or cmd.wheel.any()))
            if t<pre:
                moved+=int(cmd.move[0])
            errors.append(float((body.cursor[0]-target).norm()))
        result=dict(i=j,low=j%4==1,hit=min(errors[pre:pre+100])<=1.5,
                    hold=float(np.median(errors[pre+99:])),quiet=moved==0,
                    time_ms=distribution(cost[-125:]))
        rows.append(result)
        ck.log(out/"progress.jsonl",result)
        if j%120==119:
            print(j+1,distribution(cost[-15000:]),flush=True)
    start=rows[:120]
    ending=rows[-120:]
    rate=lambda a:100.*sum(r["hit"] for r in a)/len(a)
    report=dict(host=distribution(cost),including_render=distribution(elapsed),
           including_wakeup=distribution(late) if late else None,attempts=events,
           hits=sum(r["hit"] for r in rows),quiet=sum(r["quiet"] for r in rows[1:]),
           elapsed=time.perf_counter()-wall,first=rate(start),last=rate(ending),
           drift=rate(start)-rate(ending),endurance=len(rows)==5760 and args.pace)
    ck.record(out/"timing.json",report)
    print(report)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    cli.add_argument("--seed",type=int,default=765401)
    cli.add_argument("--ticks",type=int,default=3000)
    cli.add_argument("--pace",action="store_true")
    run(cli.parse_args())
