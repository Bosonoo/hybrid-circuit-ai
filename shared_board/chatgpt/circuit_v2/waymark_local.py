"""Run one verified local WAYMARK fit with temperature pacing."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from torch.optim.optimizer import register_optimizer_step_pre_hook
from waymark_tune import fit,FAMILIES,digest


from galley_local import Pace


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=tuple(FAMILIES))
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    cal=json.loads((args.root/"v2waymarkcalibration"/"result.json").read_bytes())
    assert cal["qualified"] and all(r["qualified"] for r in cal["rows"])
    assert cal["program"]==digest(Path(__file__).with_name("waymark_parity.py"))
    monitor=Pace()
    monitor.guard()
    handler=register_optimizer_step_pre_hook(monitor)
    try:
        fit(args.root,args.family,args.seed,"cuda",args.resume)
    finally:
        handler.remove()
        print("paced total",monitor.steps,monitor.samples,monitor.max_seen,flush=True)
