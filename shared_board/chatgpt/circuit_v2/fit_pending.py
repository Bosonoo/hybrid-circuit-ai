"""Seal the integrated transition and test its communication currents.

Training uses practice glyph stimulation. Scored interaction uses only
observations, movement, speech electrodes and their actual consequences.
"""
import argparse
from collections import Counter
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F

import assembly
import checkpoint as ck
import contract as io
from core import VOCAB
import fit_speech
from gamut_world import SWATCH
from page_fit import symbols
from paper_window import Pad,initial
import pause_school as lesson
from pending import Pending
from recital import charges,confidence,fresh,TRACE,RANK
from trainer import now
from visit_full import read,fp,write
from weave import replay,M
from witness import Witness


def direct(net,pad,rows):
    n=len(rows)
    m=max(len(s) for s,*_ in rows)
    code=torch.tensor([pad.encode(s)+[0]*(m-len(s)) for s,*_ in rows])
    length=torch.tensor([len(s) for s,*_ in rows])
    r=fresh(torch.zeros(n,1))
    for j,t in enumerate(code.unbind(1)):
        symbol=F.one_hot(t,VOCAB).float()
        r=charges(net,r,symbol,(j<length)[:,None])
    return r


def teach(net,pad):
    # Use the existing spelling projection and only practice directions.
    for i,group in enumerate((lesson.PIGMENTS,lesson.DOORS)):
        v=replay(net,pad,list(group))[:,:M]
        net.turn_roles[i].copy_(F.normalize(v[:,:TRACE].mean(0),dim=0)*TRACE**.5)
    training=lesson.prompts("train")
    samples=direct(net,pad,training)
    label=torch.tensor([r[1] for r in training])
    rank=[]
    for j in range(4):
        x=samples.line[label==j].double()
        _,s,v=torch.linalg.svd(x,full_matrices=False)
        k=int((s>1.e-5).sum())
        assert 1<=k<=RANK,(j,k,s)
        net.turn_basis[j,:k].copy_(v[:k].float())
        rank.append(k)
    return dict(n=len(training),rank=rank)


def decode(net,rgb,roles):
    alphabet=symbols()
    energy=rgb.new_zeros(len(rgb),fit_speech.NEURONS)
    previous=rgb.new_zeros(len(rgb),VOCAB)
    series=[]
    for _ in range(36):
        energy=net.voice(energy,roles,rgb,previous)
        idx=net.voice.outlet(energy).argmax(1)
        previous=F.one_hot(idx,VOCAB).float()
        series.append(idx)
    return ["".join(alphabet[k] for k in row[:row.index(0)]) if 0 in row else "[limit]"
                   for row in torch.stack(series,1).tolist()]


def test(net,pad,part):
    rows=lesson.prompts(part)
    sample=direct(net,pad,rows)
    yes,dist=confidence(sample.line,net.turn_basis)
    heard=decode(net,sample.pigment[:,1:],torch.eye(2)[:1].expand(len(rows),2))
    stats=Counter()
    bad=[]
    for i,(request,target,j,k) in enumerate(rows):
        got=int(yes[i].float().argmax()) if yes[i].any() else -1
        good=got==target
        stats["n"]+=1
        if target==0:
            stats["questions"]+=1
            correct=bool(sample.noun[i,k]>.5 and sample.noun[i].sum()<1.01 and
                 (sample.pigment[i,1:]-torch.tensor(SWATCH[j])/255.).norm()<.10)
            stats["color_and_role"]+=int(correct)
            typed=heard[i]==lesson.answer(0,j)
            stats["ask"]+=int(typed and good and correct)
            good=good and correct and typed
        if target==-1:
            stats["negative"]+=1
            stats["false"]+=int(got in (1,2))
        stats["complete"]+=int(good)
        if not good:
            bad.append(dict(row=request,wanted=target,got=got,distance=float(dist[i].min()),
                           voice=heard[i] if target==0 else ""))
    return dict(split=part,**stats,errors=bad)


@torch.no_grad()
def train(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Witness
    seed=parent.core.seed
    evidence=json.loads((ck.locate(a.checkpoint).parent/"witness.json").read_bytes())
    assert evidence["verified"] and evidence["sha256"]==fp(a.checkpoint)
    src=ck.source()
    for m in ("witness","two_paint","page","series_order","word_clock","ground"):
        assert src[m+".py"]==d["sources"][m+".py"],m
    training=read(a.voice,"cpu")
    assert training["stamp"]==fit_speech.stamp(seed) and training["step"]==600
    cfg=replace(io.Config(**d["config"]),stage="rehearse_pending")
    net=Pending(seed).eval()
    missing,extra=net.load_state_dict(parent.state_dict(),strict=False)
    assert not extra and all(k.startswith(("turn_","voice.")) for k in missing)
    net.voice.load_state_dict(training["state"])
    net.core.refresh()
    pad=Pad("cpu")
    screen=pad.image(["Yes, use it."]*2,74629)
    s=initial(net,screen)
    obs=pad.observe(screen,s)[0]
    before=parent.tick(obs,parent.initial(2))
    after=net.tick(obs,s.live)
    assert after[2].optical.shape==before[2].optical.shape
    ignored=ck.differences(before,(after[0],after[1][:-1],after[2]))
    assert ignored==0.
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,checkpoint_parent=a.checkpoint,parent_digest=fp(a.checkpoint),device="cpu",
           speech=a.voice,speech_digest=fp(a.voice),stage=cfg.stage,source_steps=600,
           solves=4,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    practice=teach(net,pad)
    stats=[test(net,pad,p) for p in ("train","held","new")]
    record=dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),sources=src,traces=info)
    pt=write(folder,"u000600",record)
    model,saved=assembly.load(pt,"cpu")
    assert type(model) is Pending
    assert ck.differences(saved["model"],net.state_dict())==0.
    for k,v in d["model"].items():
        assert torch.equal(saved["model"][k],v),k
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"pending.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
        dimensions=model.dimensions(model.initial(1)),practice=practice,tests=stats,baseline_gap=ignored))
    print(pt,practice,flush=True)
    for z in stats:
        print({k:v for k,v in z.items() if k!="errors"},z["errors"][:1],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--voice",required=True)
    train(cli.parse_args())
