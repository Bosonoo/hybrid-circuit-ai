"""A weight-identical intervention on the large view at the tray."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from join_union import neutral
from round_trip import RoundTrip
from trainer import now
from visit_full import fp,write
from visor import Visor


@torch.no_grad()
def build(a):
    torch.set_num_threads(1)
    old,d=assembly.load(a.checkpoint,"cpu")
    seed=old.core.seed
    source=parent_check(a.checkpoint,"visor.json")
    assert source["verified"] and source["thresholds"] and seed==source["seed"] and type(old) is Visor
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_roundtrip")
    src=ck.source()
    meta=dict(stage=cfg.stage,seed=seed,device="cpu",checkpoint_parent=a.checkpoint,
          source=source["sha256"],usd=0.,os_input=False,steps=0,change="previous travel scale and narrow inhibition in the verified large field")
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,assembly=meta))
    after,stored=assembly.load(pt,"cpu")
    assert type(after) is RoundTrip
    assert all(torch.equal(v,stored["model"][k]) for k,v in d["model"].items())
    st=old.initial(2)
    obs=neutral(st)
    gap=ck.differences(after.tick(obs,after.initial(2)),old.tick(obs,st))
    assert gap==0.
    dims=after.dimensions(after.initial(1))
    assert dims==source["dimensions"]
    ck.record(folder/"roundtrip.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,thresholds=True,
              dimensions=dims,neutral=gap,same=len(d["model"])))
    print(pt,gap,len(d["model"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(p.parse_args())
