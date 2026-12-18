"""Paired held endpoints. Use the archived WAVE simulator, optics and scorer unmodified."""
import argparse
import itertools
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from trainer import now
from visit_full import fp
import wave_school as school
from wave_test import Test, FULL
from well import Well

ORIGINS=(12610151,12630157)


@torch.no_grad()
def main(a):
    school.verify()
    model,d=assembly.load(a.checkpoint,a.device)
    assert type(model) is Well
    net_stage=d["config"]["stage"]
    assert net_stage in ("rehearse_well","rehearse_curve_end")
    model.cut_motion=a.arm=="feedback"
    model.freeze_phase=a.arm=="frozen"
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=model.core.seed,checkpoint=a.checkpoint,device=a.device,
             at=now(),stage=net_stage,digest=fp(a.checkpoint),origins=ORIGINS,sources=ck.source(),
             layouts=FULL,arm=a.arm,os_input=False,usd=0))
    runner=Test(model,a.device,FULL)
    for o,h,f in itertools.product(ORIGINS,(False,True),(False,True)):
        start=time.perf_counter()
        result=runner.run(o,h,f,False)
        result.update(seconds=time.perf_counter()-start,arm=a.arm,stage=net_stage)
        ck.record(folder/f"bend_{o}_{int(h)}{int(f)}.json",result)
        print(o,int(h),int(f),[r["complete"] for r in result["summary"].values()],
              [r["first"] for r in result["summary"].values()],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--arm",choices=("base","feedback","frozen"),default="base")
    cli.add_argument("--device",default="cuda")
    main(cli.parse_args())
