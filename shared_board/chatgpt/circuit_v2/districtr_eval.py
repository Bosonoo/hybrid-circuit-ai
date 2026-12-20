"""Closed loop scores, state exchanges and selective disconnections on fixed cases."""
import argparse
from pathlib import Path
import sys
import time
import json
from hashlib import sha256
import io
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from district_world import Scene,DEVELOP,panel,proof
from district_cell import ARMS,build
from districtr_run import setup,settings,digest,store,directory,compare,signature,INPUTS


from district_eval import variants,rollout,totals,grade


def measure(root,arm,seed,step):
    setup("cpu",seed)
    path=directory(root,arm,seed)
    cfg=json.loads((path/"settings.json").read_bytes())
    net=build(arm,seed)
    assert cfg==settings(arm,seed,net)
    item=torch.load(path/f"save{step:04d}.pt",map_location="cpu",weights_only=True)
    assert item["plan"]==signature(cfg) and item["step"]==step
    net.load_state_dict(item["model"])
    net.eval()
    weights=compare(net)
    assert weights==item["history"][-1]["weights"] and item["restart"]["exact"]
    for name in DEVELOP:
        world=panel(name)
        assert proof(world)==INPUTS[name]
        for variant in variants(arm,step,name):
            out=path/(f"{step}_{name}_{variant}.json")
            program=digest(Path(__file__))
            if out.exists():
                d=json.loads(out.read_bytes())
                assert d["program"]==program and d["weights"]==weights
                continue
            start=time.monotonic()
            trace,checks=rollout(net,world,variant)
            rows=grade(world,trace)
            counts=totals(rows)
            data=io.BytesIO()
            np.savez_compressed(data,**trace)
            payload=data.getvalue()
            proof_path=out.with_suffix(".npz")
            with proof_path.open("xb") as f:
                f.write(payload)
            store(out,dict(program=program,weights=weights,arm=arm,seed=seed,step=step,world=name,
                      plan=signature(cfg),exam=INPUTS[name],trace=sha256(payload).hexdigest(),
                      intervention=variant,checks=checks,scores=counts,seconds=time.monotonic()-start))
            if variant=="standard":
                print(arm,seed,step,name,*[counts[k] for k in ("chase","recall","hit","complete_both","early","stuck")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("step",type=int,choices=(1200,1600))
    x=p.parse_args()
    measure(x.root,x.arm,x.seed,x.step)
