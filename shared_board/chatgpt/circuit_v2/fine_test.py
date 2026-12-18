"""Score a different amplification on the identical reader, paper and marks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import time
import itertools
import torch
import assembly
import checkpoint as ck
from fine import Fine
from content_test import check,Test,CELLS,ORIGINS
from trainer import now
from visit_full import fp


@torch.no_grad()
def run(a):
    check()
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is Fine
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cells=CELLS
    origins=ORIGINS if a.arm=="matched" else (13910367,13930373)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,
        digest=fp(a.checkpoint),device=a.device,at=now(),sources=ck.source(),origins=origins,
        stage=d["config"]["stage"],arm=a.arm,layouts=48,cells=cells,fixture=False,
        stress=False,os_input=False,usd=0))
    experiment=Test(net,a.device,48)
    for o,(g,s) in itertools.product(origins,cells):
        before=time.perf_counter()
        doc=experiment.run(o,g,s)
        doc.update(arm=a.arm,seconds=time.perf_counter()-before)
        ck.record(folder/f"content_{o}_{g}_{s}.json",doc)
        z=doc["summary"]
        sub=[v for k,v in z.items() if k!="both"]
        print(o,g,s,[r["complete"] for r in sub],"both",z["both"],"unsafe",sum(r["unsafe"] for r in sub),
              "aliases",doc["raw_matches"],doc["new_matches"],[r["first"] for r in sub],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--arm",choices=("matched","fresh"),default="matched")
    run(p.parse_args())
