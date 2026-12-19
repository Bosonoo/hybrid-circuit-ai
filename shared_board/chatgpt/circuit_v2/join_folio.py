"""Build one unretuned full display and memory model from a verified SIGNET."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as ae
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
from folio import Folio,inherited
from join_postmark import path_gap
from join_union import neutral
import release
from signet import Signet
from trainer import now
from visit_full import fp,write


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    prior=parent_check(o.checkpoint,"signet.json")
    ref=parent_check(prior["checkpoint_parent"],"roundtrip.json")
    assert prior["source"]==ref["sha256"] and ref["thresholds"]
    assert prior["neutral"]==[0.,0.] and prior["trace_gap"]==0.
    base,state=assembly.load(o.checkpoint,"cpu")
    assert type(base) is Signet
    seed=base.core.seed
    assert prior["seed"]==ref["seed"]==seed
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    cfg=replace(Config(**state["config"]),stage="rehearse_folio")
    info=dict(stage=cfg.stage,checkpoint_parent=o.checkpoint,source=prior["source"],seed=seed,
         signet=prior["sha256"],dock=prior["dock"],dock_sha=prior["dock_sha"],thresholds=ref["thresholds"],
         device="cpu",os_input=False,usd=0.,steps=0,added=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src))
    path=write(folder,"u001000",dict(state,config=asdict(cfg),stamp=cfg.stamp(),assembly=info,sources=src))
    net,copy=assembly.load(path,"cpu")
    assert type(net) is Folio and copy["assembly"]==info
    weights=ck.differences(net.state_dict(),base.state_dict())
    initial=ck.differences(net.initial(1),base.initial(1))
    assert weights==initial==0. and net.dimensions(net.initial(1))==prior["dimensions"]
    before,after=base.initial(2),net.initial(2)
    gaps=[]
    for _ in range(2):
        obs=neutral(before)
        x,before,a=base.tick(obs,before)
        y,after,b=net.tick(obs,after)
        gaps.append(ck.differences((x,before,a),(y,after,b)))
    delta,turns=path_gap(base.core,net.core)
    assert max(gaps)==delta==0. and turns==prior["dialogue"]
    record=dict(**info,checkpoint=path,sha256=fp(path),verified=True,weight_gap=weights,initial_gap=initial,
         neutral=gaps,trace_gap=delta,dialogue=turns,dimensions=prior["dimensions"])
    assert inherited(record,parent_check)==prior
    ck.record(folder/"folio.json",record)
    rows=ae.fixtures(net,seed,o.checkpoint)
    ck.record(folder/"fixture.json",rows)
    ck.record(folder/"complete.json",dict(checkpoint=path,tests=len(rows)))
    print(seed,path,weights,initial,gaps,delta,sum(v["said"]==v["wanted"] for v in rows),
          sum(v["loss"] for v in rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
