"""Package the same trained hand with the three registered contact changes."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
from contact_time import ContactTime,COUPLINGS
from fit_mature import parent_check
from join_union import neutral
from scriber import Scriber
from trainer import now
from visit_full import write,fp


@torch.no_grad()
def join(a):
    source=parent_check(a.checkpoint,"scriber.json")
    assert source["scores"]["passed"]
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Scriber
    src=ck.source()
    for k in ("mirror","mirror_edge","page","scribe","scriber","keystroke","lead","rejoin"):
        assert src[k+".py"]==d["sources"][k+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_contacttime")
    net=assembly.architecture(cfg.stage)(cfg.seed)
    assert type(net) is ContactTime
    missing,extra=net.load_state_dict(d["model"],strict=False)
    assert missing==["time_links"] and not extra
    net.core.refresh()
    net.eval()
    if a.remove!="none":
        net.time_links[COUPLINGS.index(a.remove)]=0.
    q=net.initial(2)
    obs=neutral(q)
    y,live,p=net.tick(obs,q)
    gap=ck.differences((y,live[:-1],p),parent.tick(obs,parent.initial(2)))
    assert gap==0. and not live.priming.any()
    meta=dict(seed=cfg.seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=source["sha256"],
              remove=a.remove,strengths=net.time_links.tolist(),steps=0,device="cpu",usd=0,os_input=False)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,sources=src,at=now(),config=asdict(cfg)))
    path=write(folder,"u000400",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                              sources=src,assembly=meta))
    again,copy=assembly.load(path,"cpu")
    assert all(torch.equal(x,copy["model"][k]) for k,x in d["model"].items())
    assert ck.differences(again.tick(obs,again.initial(2)),(y,live,p))==0.
    dims=net.dimensions(q)
    assert dims["additions"]==source["dimensions"]["additions"]+3
    assert sum(dims["state"].values())==sum(source["dimensions"]["state"].values())+2
    ck.record(folder/"contacttime.json",dict(**meta,checkpoint=path,sha256=fp(path),
              dimensions=dims,neutral=gap,verified=True))
    print(path,meta["strengths"],dims["additions"],sum(dims["state"].values()),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--remove",choices=("none",*COUPLINGS),default="none")
    join(cli.parse_args())
