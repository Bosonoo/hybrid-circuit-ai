"""Fixed direction diagnostic. Only the two-by-two projection is overridden."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
from bearing import Bearing
import checkpoint as ck
from trainer import now
import ink_test as trial


@torch.no_grad()
def control(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is Bearing
    net.tip.weight.copy_(torch.eye(2,device=a.device))
    net.tip.bias.zero_()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    origins=[trial.PRACTICE] if a.fixture else trial.ORIGINS
    n=2 if a.fixture else 64
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,device=a.device,
        origins=origins,fixture=a.fixture,os_input=False,usd=0,sources=ck.source(),at=now(),layouts=n,
        fixed="unit optical direction, old learned speed and pressure"))
    run=trial.Experiment(net,a.device,n)
    for j,origin in enumerate(origins):
        for idx,kinds in enumerate(trial.RULES):
            item=run.run(origin,kinds,keep=j==0)
            item["fixed"]=True
            ck.record(folder/f"ink_{origin}_{idx}.json",item)
            for kind,z in item["summary"].items():
                print(origin,kind,"physical",z["physical"],"complete",z["complete"],
                      "forbidden",z["forbidden"],z["first"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--fixture",action="store_true")
    control(p.parse_args())
