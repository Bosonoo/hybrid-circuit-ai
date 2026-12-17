"""V2BEARING diagnostic, two optical currents immediately before the cascade."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from pen import Pen
from pen_fit import solve
from trainer import now
from visit_full import read,fp


class Bearing(Pen):
    features=2

    def activity(self,after,p):
        return p.optical[:,8:10]


def fit(a):
    started=time.perf_counter()
    pen,doc=assembly.load(a.checkpoint,"cpu")
    assert type(pen) is Pen and doc["step"]==250
    cfg=replace(io.Config(**doc["config"]),stage="rehearse_bearing")
    source=doc["traces"]
    assert source["digest"]==fp(source["observations"])
    data=read(source["observations"],"cpu")
    assert data["checkpoint"]==source["parent"] and data["digest"]==fp(source["parent"])
    assert data["config"]==doc["config"] and data["seed"]==cfg.seed
    fresh=ck.source()
    for name in ("pen","pen_fit","turn","sensor","ink_board","ink_test","contract","weave"):
        key=name+".py"
        assert doc["sources"][key]==data["sources"][key]==fresh[key]
    ck.restore(data["random"],cfg.device)
    net=Bearing(cfg.seed)
    common={k:v for k,v in pen.state_dict().items() if not k.startswith("tip.")}
    diff=net.load_state_dict(common,strict=False)
    assert not diff.unexpected_keys and set(diff.missing_keys)=={"tip.bias","tip.weight"}
    net.core.refresh()
    net.eval().requires_grad_(False)
    net.tip.requires_grad_(True)
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    ck.record(dest/"settings.json",dict(config=asdict(cfg),checkpoint=a.checkpoint,first=1,last=250,
         seed=cfg.seed,device=cfg.device,stage=cfg.stage,at=now(),sources=fresh,os_input=False,usd=0,
         reuse=source["observations"],extra="Use the prior optical direction before neural mixing"))
    y=data["intent"]
    local=data["observations"][:,404:]
    x=local/local.norm(dim=1,keepdim=True).clamp_min(1.)
    assert x.shape==y.shape and x.shape[1]==2
    opt,sched,steps=solve(net,x,y,dest,cfg.lr)
    for k,v in common.items():
        assert torch.equal(v,net.state_dict()[k])
    for key in ("ctx","scene"):
        assert ck.differences(doc[key],data[key])==0.
    pt=ck.reference(ck.save(dest,net,opt,sched,doc["ctx"],doc["scene"],cfg,250,fresh,
        dict(parent=a.checkpoint,observations=source["observations"],digest=source["digest"],updates=steps)))
    loaded,after=assembly.load(pt,cfg.device)
    assert ck.differences(loaded.state_dict(),net.state_dict())==0.
    assert after["stream_position"]==doc["stream_position"]
    for row in data["logs"]:
        ck.log(dest/"observations.jsonl",dict(row,reused=True))
    info=dict(seed=cfg.seed,stage=cfg.stage,through=250,step=250,checkpoint=pt,verified=True,n=len(y),
         archived=source["observations"],fitted=6,episodes=cfg.batch*8,layouts=128,reused=True,
         per_stream=after["stream_position"],exposure=cfg.batch*8*cfg.ticks,
         elapsed=time.perf_counter()-started,seconds=0.,first=steps[0],last=steps[-1],
         matrix=net.tip.weight.detach().tolist(),bias=net.tip.bias.detach().tolist(),
         dimensions=net.dimensions(net.initial(1)),usd=0)
    ck.record(dest/"summary.json",info)
    print(pt,info["matrix"],info["bias"],info["last"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    fit(cli.parse_args())
