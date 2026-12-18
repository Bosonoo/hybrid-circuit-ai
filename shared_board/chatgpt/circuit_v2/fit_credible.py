"""Add only the two preregistered coefficients from the optical fit."""
import argparse
from dataclasses import replace,asdict
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
from backoff import Backoff
import checkpoint as ck
from contract import Config
from credible import Credible
from fit_linecheck import calibration
from fit_mature import parent_check
from join_union import neutral
from trainer import now
from visit_full import fp,write


@torch.no_grad()
def build(a):
    before=parent_check(a.checkpoint,"backoff.json")
    lab=json.loads((ck.private(a.fit)/"practice.json").read_bytes())
    assert lab["source"]==before["sha256"] and a.checkpoint==lab["checkpoint"]
    net,old=assembly.load(a.checkpoint,"cpu")
    assert type(net) is Backoff and net.core.seed==before["seed"]==lab["seed"]
    curves=calibration(net.known_ink,net.core.seed)
    assert curves==lab["curves"]
    cfg=replace(Config(**old["config"]),stage="rehearse_credible")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=cfg.seed,stage=cfg.stage,fit=a.fit,checkpoint_parent=a.checkpoint,
              source=before["sha256"],device="cpu",steps=0,usd=0,os_input=False)
    src=ck.source()
    ck.record(folder/"settings.json",dict(**meta,config=asdict(cfg),at=now(),sources=src))
    result=assembly.architecture(cfg.stage)(cfg.seed).eval()
    assert type(result) is Credible
    missing,extra=result.load_state_dict(old["model"],strict=False)
    assert not extra and missing==["integrity"]
    result.integrity.copy_(torch.tensor(curves["alignment"]["coefficient"]))
    result.core.refresh()
    start=result.initial(2)
    obs=neutral(start)
    y,m,eye=result.tick(obs,start)
    assert not m.doubt.any()
    delta=ck.differences((y,type(net.initial(2))(*m[:-1]),eye),net.tick(obs,net.initial(2)))
    assert delta==0.
    pt=write(folder,"u001000",dict(old,model=result.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),
                            sources=src,assembly=meta))
    after,saved=assembly.load(pt,"cpu")
    assert type(after) is Credible
    assert ck.differences(after.tick(obs,after.initial(2)),(y,m,eye))==0.
    assert all(torch.equal(v,saved["model"][k]) for k,v in old["model"].items())
    dims=after.dimensions(after.initial(1))
    assert dims["additions"]==before["dimensions"]["additions"]+2
    ck.record(folder/"credible.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,
             neutral=delta,dimensions=dims,same=len(old["model"]),repeated=True))
    print(pt,delta,dims["additions"],sum(dims["state"].values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--fit",required=True)
    p.add_argument("--name",required=True)
    build(p.parse_args())
