"""Re-solve a single projection on practice, requiring all three prior gates."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from fit_say import stimuli,cases
from join_union import neutral
from preamble import project,NEW
from quiet_ink import QuietInk
from trainer import now
from visit_full import write,fp


KEY="joined.directions"


def evidence():
    tests=[]
    for i in (1,2,3):
        source=ck.private("v2preamble"+str(i))/"preamble.json"
        d=json.loads(source.read_bytes())
        assert d["privileged"] and d["seed"]==i and d["inputs"]==NEW
        assert d["gates"]["circuit_cross"]["qualified"]
        assert d["source"]==fp(d["checkpoint"])
        tests.append(d)
    return tests


@torch.no_grad()
def build(a):
    studies=evidence()
    earlier=parent_check(a.checkpoint,"quietink.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    assert type(parent) is QuietInk and all(x["passed"] for x in earlier["checks"])
    source=studies[seed-1]
    prior,old=assembly.load(source["checkpoint"],"cpu")
    same=[k for k in old["model"] if k in d["model"] and
          torch.equal(d["model"][k],old["model"][k])]
    assert all(k in same for k in old["model"] if k.startswith(("sentence.","joined.","turn_roles",
                                 "spelling_signs","spelling_active","recognise.")))
    assert KEY in same
    lessons={"train":cases()["train"]}
    x=stimuli(parent,lessons)["train"]
    assert ck.differences(x,stimuli(prior,lessons)["train"])==0.
    projected,records=project(x)
    assert json.loads(json.dumps(records))==source["settings"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_phrase")
    model=assembly.architecture(cfg.stage)(seed).eval()
    model.load_state_dict(d["model"],strict=True)
    model.core.refresh()
    model.joined.load_state_dict(projected.state_dict(),strict=True)
    st=model.initial(2)
    image=neutral(st)
    assert ck.differences(st,parent.initial(2))==0.
    result=model.tick(image,st)
    gap=ck.differences(result,parent.tick(image,parent.initial(2)))
    assert gap==0.
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=earlier["sha256"],
        diagnostic=source["checkpoint"],reused=len(same),study="v2preamble"+str(seed),
        device="cpu",updates=0,solves=2,changed=[KEY],records=records,usd=0,os_input=False)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    payload=dict(d,model=model.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000600",payload)
    other,v=assembly.load(pt,"cpu")
    assert type(other) is QuietInk and ck.differences(payload,v)==0.
    assert ck.differences(other.tick(image,other.initial(2)),result)==0.
    diff=[k for k,t in d["model"].items() if not torch.equal(v["model"][k],t)]
    assert diff==[KEY]
    ck.record(folder/"phrase.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
          neutral=gap,dimensions=model.dimensions(model.initial(1))))
    print(pt,info["changed"],gap,[v["rank"] for v in records],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(p.parse_args())
