"""Verify zero weight or live-state additions for shared measurement of the reply."""
from pathlib import Path
import argparse
from dataclasses import replace,asdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
from contract import Config
from contact_time import ContactTime
from reflect import Reflect
from fit_mature import parent_check
from join_union import neutral
from trainer import now
from visit_full import write,fp


@torch.no_grad()
def join(a):
    base=parent_check(a.checkpoint,"contacttime.json")
    assert base["remove"]=="none"
    origin,saved=assembly.load(a.checkpoint,"cpu")
    assert type(origin) is ContactTime
    cfg=replace(Config(**saved["config"]),stage="rehearse_reflect")
    net=assembly.architecture(cfg.stage)(cfg.seed).eval()
    assert type(net) is Reflect
    src=ck.source()
    for key in ("mirror","mirror_edge","contact_time","scribe","scriber","keystroke","lead","rejoin"):
        assert saved["sources"][key+".py"]==src[key+".py"]
    net.load_state_dict(saved["model"],strict=True)
    net.core.refresh()
    live=net.initial(2)
    obs=neutral(live)
    out=net.tick(obs,live)
    delta=ck.differences(out,origin.tick(obs,origin.initial(2)))
    assert delta==0.
    info=dict(seed=cfg.seed,stage=cfg.stage,source=base["sha256"],checkpoint_parent=a.checkpoint,
              neutral=delta,device="cpu",steps=0,usd=0,os_input=False)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    path=write(folder,"u000400",dict(saved,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                  sources=src,assembly=info))
    again,d=assembly.load(path,"cpu")
    assert ck.differences(d["model"],saved["model"])==0.
    assert ck.differences(again.tick(obs,again.initial(2)),out)==0.
    dims=net.dimensions(live)
    assert dims==base["dimensions"]
    ck.record(folder/"reflect.json",dict(**info,checkpoint=path,sha256=fp(path),
                  dimensions=dims,verified=True))
    print(path,delta,dims["additions"],sum(dims["state"].values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    join(p.parse_args())
