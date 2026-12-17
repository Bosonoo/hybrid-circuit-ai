"""Teach an optical prediction from the original 6,144 mutable links."""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
import contract as io
from fit_hue import minimum,RIDGE
from gamut import Gamut
import gamut_world as env
import hue_world
from ink_current import Pigment
import paper_window as w
import read_reply as rr
from trainer import now
from visit_full import fp,write,TOTAL


@torch.no_grad()
def run(a):
    start=time.perf_counter()
    old,d=assembly.load(a.checkpoint,"cpu")
    assert type(old) is Pigment
    provenance=json.loads((ck.locate(a.checkpoint).parent/"subtraction.json").read_bytes())
    assert provenance["verified"] and provenance["sha256"]==fp(a.checkpoint)
    src=ck.source()
    for name in ("core","paper_window","colour","hue","hue_margin","draft","tight_wave","ink_current"):
        assert d["sources"][name+".py"]==src[name+".py"],name
    seed=old.core.seed
    model=Gamut(seed).eval()
    missing=model.load_state_dict(old.state_dict(),strict=False)
    assert missing.missing_keys==["reflectance.weight"] and not missing.unexpected_keys
    model.core.refresh()
    origin=env.TRAIN+seed
    first,last=env.train(seed)
    n=len(first)
    total=TOTAL*2
    cfg=io.Config(seed=seed,batch=n,ticks=total//8,stage="rehearse_gamut",device="cpu",horizon=250)
    assert ck.position(cfg,d["step"])==total
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=seed,device="cpu",checkpoint=a.checkpoint,digest=fp(a.checkpoint),
        origin=origin,config=asdict(cfg),at=now(),sources=src,ridge=RIDGE,solves=1,updates=0,os_input=False,usd=0))
    pad=w.Pad("cpu")
    reader=state=None
    memory=[]
    names=[[env.COLOURS[i] for i in ls] for ls in (first,last)]
    turns=[]
    for j,(text,expected) in enumerate(hue_world.lesson(*names)):
        screen=pad.image(text,origin+j*997)
        if reader is None:
            reader=w.Loop(old,pad,screen)
        before=w.initial(old,screen,state)
        state,tape=reader.run(screen,before,TOTAL)
        scores=rr.analyse(pad,tape,text,expected)
        tally={k:sum(r[k] for r in scores) for k in ("seen","typed","complete","wrong","button","motion","stuck")}
        memory.append(state.live.charges.links.flatten(1)-.5)
        ck.log(folder/"history.jsonl",dict(turn=j,summary=tally,rows=scores))
        turns.append(tally)
        print(j,tally,flush=True)
    goal=torch.tensor(np.array([env.example(i) for i in first+last])).float()
    x=torch.cat(memory)
    model.reflectance.weight.copy_(minimum(x,goal))
    estimate=model.reflectance(x)
    residual=(estimate-goal).norm(dim=1)
    assert torch.isfinite(residual).all()
    for k,v in old.state_dict().items():
        assert torch.equal(v,model.state_dict()[k]),k
    fit=dict(n=len(x),within40=int((residual<=.04).sum()),worst=float(residual.max()),mean=float(residual.mean()))
    ck.record(folder/"examples.json",dict(initial=first,last=last,goal=goal.tolist(),estimated=estimate.tolist()))
    # The new projection is isolated from both dialogue pages. Confirm the
    # last turn with the learned current connected.
    final,again=w.Loop(model,pad,screen).run(screen,before,TOTAL)
    assert ck.differences(tape,again)==ck.differences(final,state)==0.
    payload=dict(d,model=model.state_dict(),stamp=cfg.stamp(),config=asdict(cfg),optimizer={},scheduler={},
        ctx=final._asdict(),scene=screen._asdict(),stream_position=total,position_schema=2,random=ck.rng("cpu"),
        traces=dict(parent=a.checkpoint,digest=fp(a.checkpoint),solves=1,updates=0),sources=src)
    pt=write(folder,"u000250",payload)
    net,saved=assembly.load(pt,"cpu")
    for k in ("ctx","scene","random","model","stream_position"):
        assert ck.differences(saved[k],payload[k])==0.,k
    assert ck.differences(net.state_dict(),model.state_dict())==0.
    ck.record(folder/"reflectance.json",dict(seed=seed,checkpoint=pt,sha256=fp(pt),parent=a.checkpoint,
          verified=True,training=fit,turns=turns,solves=1,updates=0,per_stream=total,coefficients=18432,
          seconds=time.perf_counter()-start,dimensions=model.dimensions(model.initial(1)),usd=0))
    print(pt,fit,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
