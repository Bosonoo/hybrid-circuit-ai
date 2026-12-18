"""The only ALIAS change is a positive scale estimated in practice."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import Alias,prefix
import alias_school as school
import assembly
import checkpoint as ck
import contract as io
from paper_window import Pad
from trainer import now
from visit_full import fp,write
from weave import replay


class Centered(Alias):
    pass


def scale(values,y):
    neg=values.masked_fill(y,-torch.inf).amax(0)
    pos=values.masked_fill(~y,torch.inf).amin(0)
    assert (neg<pos).all()
    old=((values>.8)==y).all(0)
    return torch.where(old,1.,1.60/(neg+pos)),neg,pos


@torch.no_grad()
def revise(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Alias
    seed=parent.core.seed
    src=ck.source()
    for k in ("alias_memory","alias_school","fit_alias","desk","rearm","mini_windows",
              "weave","word_contact","duet","content","fine","paint_proof","contract","paperlight"):
        assert src[k+".py"]==d["sources"][k+".py"],k
    base=json.loads((ck.locate(a.checkpoint).parent/"enrol.json").read_bytes())
    assert base["verified"] and fp(a.checkpoint)==base["sha256"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_centered")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",arm="centered",
              solves=0,updates=0,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    x,y=zip(*school.teaching(seed))
    y=torch.tensor(y,dtype=torch.bool)
    codes=prefix(replay(parent,Pad("cpu"),x))
    values=parent.enrol(codes)
    gain,neg,pos=scale(values,y)
    model=Centered(seed).eval()
    model.load_state_dict(parent.state_dict())
    model.enrol.weight.mul_(gain[:,None])
    model.core.refresh()
    v=model.enrol(codes)
    full=lambda w:int(((w>.8)==y).all(1).sum())
    p=dict(n=len(x),before=full(values),after=full(v),max_negative=neg.tolist(),
           min_positive=pos.tolist(),scale=gain.tolist())
    for k,val in parent.state_dict().items():
        if k!="enrol.weight":
            assert torch.equal(val,model.state_dict()[k])
    obj=dict(d,model=model.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Centered
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(saved[k],obj[k])==0.,k
    ck.record(folder/"centered.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1)),practice=p))
    print(pt,p,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from alias_center import revise as run
    run(cli.parse_args())
