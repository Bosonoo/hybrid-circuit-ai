"""Local optional pacing for the unmodified deterministic GALLEYR trainer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from torch.optim.optimizer import register_optimizer_step_pre_hook
from galley_tune import fit,FAMILIES,digest


class Pace:
    def __init__(self):
        self.next=0.
        self.checked=-1.e4
        self.max_seen=0
        self.steps=0
        self.samples=0

    def read(self):
        data=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu",
                                      "--format=csv,noheader,nounits","-i","0"],timeout=12)
        value=int(data.strip())
        assert 0<value<100
        self.checked=time.monotonic()
        self.samples+=1
        self.max_seen=max(self.max_seen,value)
        return value

    def guard(self):
        if time.monotonic()-self.checked<8:
            return
        start=time.monotonic()
        temp=self.read()
        if temp>=77:
            while temp>72:
                if temp>=82 or time.monotonic()-start>135:
                    raise RuntimeError("pause local training")
                time.sleep(6)
                temp=self.read()

    def __call__(self,optimizer,args,kwargs):
        self.guard()
        if time.monotonic()<self.next:
            time.sleep(max(0.,self.next-time.monotonic()))
        self.next=time.monotonic()+.24
        self.steps+=1
        if self.steps%200==0:
            print("paced",self.steps,self.samples,self.max_seen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=tuple(FAMILIES))
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    cal=json.loads((args.root/"v2galleycalibration"/"result.json").read_bytes())
    assert cal["qualified"] and all(r["qualified"] for r in cal["rows"])
    assert cal["program"]==digest(Path(__file__).with_name("galley_parity.py"))
    monitor=Pace()
    monitor.guard()
    handler=register_optimizer_step_pre_hook(monitor)
    try:
        fit(args.root,args.family,args.seed,"cuda",args.resume)
    finally:
        handler.remove()
        print("paced total",monitor.steps,monitor.samples,monitor.max_seen,flush=True)
