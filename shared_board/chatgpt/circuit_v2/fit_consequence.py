"""Attach a qualified differential and fit only the incoming question pattern."""
import argparse
from dataclasses import replace,asdict
from itertools import product
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from alias_run import proof
from assent import support
from compare_hand import Compare,ROWS,GAP,discuss_only
from comparison_scores import recount
from contract import Config
from fit_mature import parent_check
from fit_say import series,cases
from fourth_line import Open
from join_union import neutral
from local_order import restrict
from paper_window import Pad
from pause_school import line
from recital import TRACE
from series_order import residual
from trainer import now
from visit_full import write,read,fp


FORM="What would a {colour} {noun} look like?"


def phrases(held):
    return [(line(FORM,j,k),0,j,k) for j,k in product(range(10),range(4))
            if ((j+k)%4==0)==held]


def endings(net,pad,rows):
    z=series(net,pad,rows)
    x=z.drive
    v=x.new_zeros(len(x),TRACE)
    q=x.new_zeros(len(x),net.voice.outlet.in_features)
    for i,event in enumerate(x.unbind(1)):
        active=(z.length>i)[:,None]
        v=torch.where(active,net.sentence(event,v),v)
        q=torch.where(active,net.joined(event,q),q)
    return v,restrict(net.sentence.selection(v),q),z.bound


def calibrate(parent,pad):
    names=phrases(False)
    v,_,bound=endings(parent,pad,names)
    assert len(names)==30 and bound.all()
    directions,eig=support(v)
    assert 0<len(directions)<=ROWS
    fitted=torch.zeros(ROWS,TRACE)
    fitted[:len(directions)]=directions
    return fitted,dict(trials=len(names),cutoff=GAP,rank=len(directions),
                       proof=proof(v),singular=eig[:ROWS+1].tolist())


def scope(net,pad):
    seen=phrases(False)
    fresh=phrases(True)
    assert len(fresh)==10 and fresh[0][0]=="What would a red door look like?"
    scores={}
    for family,rows in {"practice":seen,"unseen":fresh,**cases()}.items():
        v,roles,bound=endings(net,pad,rows)
        detail=net.descriptive(v)
        intent=torch.cat(discuss_only(detail,*roles.split(1,1)),1)
        question=family in ("practice","unseen")
        target=torch.ones_like(detail) if question else torch.zeros_like(detail)
        correct=(detail==target) & (bound[:,None] if question else True)
        new_permission=(~roles[:,1:3])&intent[:,1:3]
        edits=(intent!=roles).any(1)
        gap=residual(v,net.descriptions)
        ok=bool(correct.all() and not new_permission.any() and
                (intent[:,0].all() if question else not edits.any()))
        scores[family]=dict(n=len(rows),measured=int(detail.sum()),correct=int(correct.sum()),
           displaced=int(edits.sum()),raised=int(new_permission.any(1).sum()),
           nearest=float(gap.min()),farthest=float(gap.max()),passed=ok)
    return scores


def verify_voice(parent,seed,item):
    path=ck.locate(item)
    info=json.loads((path.parent/"comparison.json").read_bytes())
    assert info["seed"]==seed and info["source"]==parent["sha256"]
    assert info["checkpoint"]==item and info["sha256"]==fp(item)
    assert info["method"]=="inherit" and info["steps"]==info["last"]==1000
    assert not (info["os_input"] or info["usd"])
    assert recount(info)["passed"]
    voice=read(item,"cpu")
    assert voice["digest"]==info["digest"] and voice["practice"]==info["practice"]
    return voice["state"]


@torch.no_grad()
def build(a):
    prior=parent_check(a.checkpoint,"open.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    assert type(parent) is Open and seed==prior["seed"] and prior["grades"]["shared"]
    voice=verify_voice(prior,seed,a.voice)
    pad=Pad("cpu")
    cfg=replace(Config(**d["config"]),stage="rehearse_compare")
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=prior["sha256"],
         voice=a.voice,voice_sha256=fp(a.voice),steps=0,svd=1,device="cpu",os_input=False,usd=0)
    ck.record(dest/"settings.json",dict(**meta,sources=src,config=asdict(cfg),at=now()))
    basis,lesson=calibrate(parent,pad)
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is Compare
    state=dict(d["model"],descriptions=basis)
    state.update({"voice."+k:v for k,v in voice.items()})
    net.load_state_dict(state,strict=True)
    net.core.refresh()
    start=net.initial(2)
    obs=neutral(start)
    original=parent.tick(obs,parent.initial(2))
    gap=ck.differences(net.tick(obs,start),original)
    assert gap==0.
    pt=write(dest,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                               sources=src,assembly=dict(**meta,lesson=lesson)))
    after,saved=assembly.load(pt,"cpu")
    changed=[k for k,v in d["model"].items() if not torch.equal(v,saved["model"][k])]
    assert all(k.startswith("voice.") for k in changed)
    assert all(torch.equal(v,saved["model"][k]) for k,v in state.items())
    assert ck.differences(after.tick(obs,after.initial(2)),original)==0.
    dims=after.dimensions(after.initial(1))
    assert dims["state"]==prior["dimensions"]["state"]
    assert dims["additions"]==prior["dimensions"]["additions"]+ROWS*TRACE+4*192
    practice=dict(**meta,checkpoint=pt,sha256=fp(pt),dimensions=dims,same=len(d["model"])-len(changed),
                  neutral=gap,changed=changed,lesson=lesson,contact=proof(basis))
    ck.record(dest/"practice.json",practice)
    scores=scope(after,pad)
    ok=all(x["passed"] for x in scores.values())
    ck.record(dest/"compare.json",dict(**practice,verified=True,accept=ok,scores=scores))
    print(seed,pt,lesson["rank"],dims,ok)
    print({k:[x["correct"],x["n"],x["raised"]] for k,x in scores.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--voice",required=True)
    p.add_argument("--name",required=True)
    build(p.parse_args())
