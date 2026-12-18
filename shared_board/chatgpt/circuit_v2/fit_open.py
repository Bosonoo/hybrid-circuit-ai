"""Package only after saving the fitted new opening, before query evaluation."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
from alias_run import proof
from arrive import Arrive
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
from fourth_line import Open
from join_union import neutral
from open_practice import fit,direct
from paper_window import Pad
from trainer import now
from visit_full import write,fp


@torch.no_grad()
def build(a):
    before=parent_check(a.checkpoint,"arrive.json")
    assert before["verified"] and before["held"]["passed"]
    parent,d=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    assert type(parent) is Arrive and seed==before["seed"]
    pad=Pad("cpu")
    cfg=replace(Config(**d["config"]),stage="rehearse_open")
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=before["sha256"],
         steps=0,svd=3,device="cpu",os_input=False,usd=0)
    ck.record(dest/"settings.json",dict(**meta,sources=src,config=asdict(cfg),at=now()))
    weights,lesson=fit(parent,pad,seed)
    assert not lesson["seen"]
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is Open
    net.load_state_dict(dict(d["model"],syntax=weights["shared"]),strict=True)
    net.core.refresh()
    start=net.initial(2)
    obs=neutral(start)
    original=parent.tick(obs,parent.initial(2))
    gap=ck.differences(net.tick(obs,start),original)
    assert gap==0.
    pt=write(dest,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                              sources=src,assembly=dict(**meta,lesson=lesson)))
    after,stored=assembly.load(pt,"cpu")
    changed=[k for k,v in d["model"].items() if not torch.equal(v,stored["model"][k])]
    assert changed==["syntax"]
    assert torch.equal(weights["shared"],stored["model"]["syntax"])
    assert ck.differences(after.tick(obs,after.initial(2)),original)==0.
    dims=after.dimensions(after.initial(1))
    assert dims["state"]==before["dimensions"]["state"]
    assert dims["additions"]==before["dimensions"]["additions"]+80
    calibration=dict(**meta,checkpoint=pt,neutral=gap,dimensions=dims,sha256=fp(pt),
          same=len(d["model"])-1,changed=changed,lesson=lesson,contact=proof(after.syntax))
    ck.record(dest/"practice.json",calibration)
    results=direct(parent,pad,weights)
    grades={name:all(r["passed"] for r in results if r["method"]==name) for name in weights}
    ck.record(dest/"open.json",dict(**calibration,verified=True,cases=results,grades=grades))
    print(pt,lesson,grades)
    for name in weights:
        print(name,[(r["group"],r["correct"]) for r in results if r["method"]==name and not r["passed"]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(p.parse_args())
