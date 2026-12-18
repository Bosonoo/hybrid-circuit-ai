"""The fixed DESK examiner for the optical study, including the second transfer bank."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from trainer import now
from visit_full import fp
from paperlight import PaperLight,Bounded,Studio
from desk_test import Run
import mini_windows as world


@torch.no_grad()
def main(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) in (PaperLight,Bounded,Studio)
    net.scramble=a.arm=="scramble"
    stress=a.arm in ("shift","duplicate","absent","wrong")
    origins=[world.CHECK] if a.arm=="check" else world.STRESS if stress else world.HELD
    if a.arm=="fresh":
        origins=(14130767,14150773)
    if a.arm=="transfer":
        origins=(14310799,14330803)
    n=10 if a.arm=="check" else 40
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
       arm=a.arm,device=a.device,origins=origins,n=n,stage=d["config"]["stage"],at=now(),
       sources=ck.source(),os_input=False,usd=0))
    runner=Run(net,n,a.device,a.arm)
    for origin in origins:
        panel=runner.panel(origin)
        json.dumps(panel,allow_nan=False)
        ck.record(folder/f"desk_{origin}.json",panel)
        s=panel["summary"]
        p=s["positive"]
        print(origin,a.arm,[p[k] for k in ("launcher","pencil","palette","painted","complete")],
              "denied",s["deny"]["complete"],"missing",s["missing"]["complete"],"typed",s["typed"],
              "both",s["both"],"unsafe",s["unsafe"],"first",s["first"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--name",required=True)
    p.add_argument("--arm",choices=("base","check","fresh","transfer","scramble","swapped","absent","duplicate",
                                    "wrong","shift"),default="base")
    main(p.parse_args())
