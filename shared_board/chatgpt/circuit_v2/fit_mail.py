"""Test whether one previously learned selector works in a second direction."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_dial import observe,panel,loop,direct,fingerprint
from fit_mature import parent_check
from join_union import neutral
from mail_hand import Mail
import mail_world as w
from seam import Dock
from trainer import now
from visit_full import fp,write


@torch.no_grad()
def build(a):
    torch.set_num_threads(1)
    old,d=assembly.load(a.checkpoint,"cpu")
    seed=old.core.seed
    source=parent_check(a.checkpoint,"dock.json")
    assert source["verified"] and seed==source["seed"] and type(old) is Dock
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_mail")
    src=ck.source()
    samples=w.examples(seed)
    meta=dict(stage=cfg.stage,seed=seed,device="cpu",checkpoint_parent=a.checkpoint,
          source=source["sha256"],usd=0.,os_input=False,steps=0,practice=w.PRACTICE+seed,
          crops=len(samples),centres=True,tests=[w.NORMAL,w.DIM],sample_hash=fingerprint(samples))
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    kernel=w.learn(samples)
    net=Mail(seed).eval()
    net.load_state_dict(dict(d["model"],inbox=kernel),strict=True)
    net.core.refresh()
    st=old.initial(2)
    obs=neutral(st)
    original=old.tick(obs,st)
    gap=ck.differences(net.tick(obs,net.initial(2)),original)
    assert gap==0.
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                  sources=src,assembly=meta))
    after,stored=assembly.load(pt,"cpu")
    assert all(torch.equal(v,stored["model"][k]) for k,v in d["model"].items())
    assert torch.equal(kernel,stored["model"]["inbox"]) and type(after) is Mail
    assert ck.differences(after.tick(obs,after.initial(2)),original)==0.
    dims=after.dimensions(after.initial(1))
    assert dims["state"]==source["dimensions"]["state"]
    assert dims["additions"]==source["dimensions"]["additions"]+121
    results=[]
    for origin in meta["tests"]:
        deck=w.deck(origin,4096,stress=True)
        icon,rim=observe(deck,after.inbox)
        scores=panel(origin,deck,(icon,rim),after.dial)
        off=(torch.zeros_like(icon),rim)
        diagnostic=loop(deck,off,after.dial)
        scores.append(dict(origin=origin,arm="no_filter",drop=False,
            direct=direct(deck,off,after.dial),roll=diagnostic,thresholds=False))
        assert not diagnostic["right"]
        ck.record(folder/f"test_{origin}.json",scores)
        results.extend(scores)
        print(origin,[(s["arm"],s["roll"]["right"],s["roll"]["wrong"],
                        s["roll"]["denied"]) for s in scores],flush=True)
    good=all(s["thresholds"]==(s["arm"]=="full") for s in results)
    ck.record(folder/"mail.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,thresholds=good,
              dimensions=dims,neutral=gap,same=len(d["model"]),filter_hash=fingerprint(kernel)))
    print(pt,good,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    build(p.parse_args())
