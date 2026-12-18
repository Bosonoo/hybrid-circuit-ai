"""Package a single electrical change. No learning or label access."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from contract import Config
from distinguish import Distinguish
from fit_mature import parent_check
from join_union import neutral
from trainer import now
from visit_full import write,fp
from width import Width


@torch.no_grad()
def convert(a):
    before=parent_check(a.checkpoint,"width.json")
    assert before["scores"]["passed"]
    old,saved=assembly.load(a.checkpoint,"cpu")
    assert type(old) is Width
    source=ck.source()
    for path in ("width","contact_time","backoff","alias_memory","desk","two_paint","mirror","rejoin"):
        assert source[path+".py"]==saved["sources"][path+".py"]
    cfg=replace(Config(**saved["config"]),stage="rehearse_distinguish")
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,stage=cfg.stage,source=before["sha256"],checkpoint_parent=a.checkpoint,
              device="cpu",steps=0,solves=0,usd=0,os_input=False)
    ck.record(dest/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    net=assembly.architecture(cfg.stage)(cfg.seed)
    assert type(net) is Distinguish
    net.load_state_dict(saved["model"],strict=True)
    net.core.refresh()
    net.eval()
    start=net.initial(2)
    dims=net.dimensions(start)
    assert dims==old.dimensions(old.initial(2))
    obs=neutral(start)
    first=net.tick(obs,start)
    gap=ck.differences(old.tick(obs,old.initial(2)),first)
    assert gap==0.
    pt=write(dest,"u001000",dict(saved,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                                  sources=source,assembly=info))
    after,package=assembly.load(pt,"cpu")
    assert type(after) is Distinguish
    assert all(torch.equal(v,package["model"][k]) for k,v in saved["model"].items())
    assert ck.differences(after.tick(obs,after.initial(2)),first)==0.
    ck.record(dest/"distinguish.json",dict(**info,checkpoint=pt,verified=True,neutral=gap,
         dimensions=dims,sha256=fp(pt),same=len(saved["model"])))
    print(pt,len(saved["model"]),gap,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    convert(p.parse_args())
