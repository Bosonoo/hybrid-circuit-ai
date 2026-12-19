"""Carry every measured BELL coefficient into a two-contact change in dynamics."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import bell
from bell_retry import CHOICES
import checkpoint as ck
import checks
from contract import Config
from fit_mature import parent_check
from join_bell import compare
import release
from trainer import now
from visit_full import fp,write


@torch.no_grad()
def build(a):
    torch.set_num_threads(1)
    release.legacy().cl.FAST["on"]=False
    root=ck.private(a.name)
    previous=ck.private(a.previous)
    if not (previous/"complete.json").is_file():
        raise ValueError("Missing BELL comparison")
    root.mkdir(exist_ok=False)
    code=ck.source()
    ck.record(root/"settings.json",dict(at=now(),sources=code,device="cpu",previous=a.previous,
                     usd=0.,os_input=False,updates=0))
    outputs={}
    for arm,model in CHOICES.items():
        parent=a.previous+"/"+arm+".pt"
        reference=parent_check(parent,arm+".json")
        prior,d=assembly.load(parent,"cpu")
        assert type(prior) is bell.CHOICES[arm] and prior.kind==arm
        seed=reference["seed"]
        assert prior.core.seed==seed
        stage="rehearse_bellr_"+arm
        cfg=replace(Config(**d["config"]),stage=stage)
        info=dict(stage=stage,seed=seed,arm=arm,source=reference["source"],donor=reference["donor"],
                 checkpoint_parent=parent,earlier=reference["sha256"],added=200,fixed=88,state=28,
                 device="cpu",usd=0.,os_input=False,updates=0)
        pt=write(root,arm,dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=code,assembly=info))
        net,z=assembly.load(pt,"cpu")
        assert type(net) is model and z["assembly"]==info
        assert ck.differences(net.state_dict(),prior.state_dict())==0.
        dims=net.dimensions(net.initial(1))
        assert dims["state"]["timing"]==28 and dims["additions"]==reference["dimensions"]["additions"]
        old=dims["state"].copy()
        old["timing"]-=2
        assert old==reference["dimensions"]["state"]
        base,_=assembly.load(reference["parent"],"cpu")
        errors=compare(net,base)
        fixture=checks.retention(net,seed)
        assert fixture["answers"]==reference["fixture"]["answers"] and max(errors)==0.
        outputs[arm]=fp(pt)
        ck.record(root/(arm+".json"),dict(**info,checkpoint=pt,sha256=outputs[arm],verified=True,
                  dimensions=dims,errors=errors,fixture=fixture))
        print(seed,arm,"extra",2,"neutral",errors,"old",fixture["correct"],flush=True)
    ck.record(root/"complete.json",dict(seed=seed,outputs=outputs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--previous",required=True)
    cli.add_argument("--name",required=True)
    build(cli.parse_args())
