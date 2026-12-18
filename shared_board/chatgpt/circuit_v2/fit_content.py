"""Estimate a scalar word stimulus from observed displacement and permission.

The training-only monitor can align the closed-letter current with the
demonstration. It never assigns names, parts of speech, shape classes or
order labels to any word. Old and new body voltage levels stay unchanged.
"""
import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from agreement import Agreement
import assembly
import checkpoint as ck
from content import Content,Open,code,write as integrate
import contract as io
from draft import contacts
from duet import features,clock,TERMS
import duet_school as school
from fit_draft import drawscan,solve,RIDGE
from fit_hue import previous
from fit_relation import difference,POINTS
from hue_world import PRACTICE
import paper_window as w
from trainer import now
from visit_full import fp,write
from weave import M,move,replay
import word_world


def events(net,pad,lines):
    """Align the practice recordings only with completed electrical words."""
    width=max(map(len,lines))+1
    symbols=torch.tensor([pad.encode(s)+[0]*(width-len(s)) for s in lines])
    live=torch.zeros(len(lines),2*M)
    prev=torch.zeros(len(lines),1,dtype=torch.bool)
    logs=[]
    for idx in symbols.T:
        active=net.spelling_active[idx]>.5
        logs.append(torch.where(prev&~active,live[:,:M],0.))
        live=move(live,active,prev,net.spelling_signs[idx])
        prev=active
    word=torch.stack(logs,1)
    assert torch.allclose(word.sum(1),live[:,M:],atol=1.e-5)
    return word


def credit(word,enabled,path):
    active=word.abs().amax(2)>.001
    different,inverse=torch.unique(word[active],dim=0,return_inverse=True)
    row=torch.arange(len(word))[:,None].expand_as(active)[active]
    present=torch.zeros(len(different),len(active),dtype=torch.float64)
    present[inverse,row]=1.
    taken=present[:,enabled]
    count=taken.sum(1)
    y=path[:,:,:2].flatten(1).double()
    means=taken@(y-y.mean(0))/count[:,None].clamp_min(1.)
    delta=means.square().mean(1).sqrt()
    pulse=((delta>.25)|(count==0.)).float()
    return different,pulse,dict(groups=len(count),unobserved=int((count==0.).sum()),
              directional=int((delta>.25).sum()),nuisance=int((pulse==0.).sum()),
              sizes=sorted(round(float(x),5) for x in delta))


def representation(model,words):
    z=words.new_zeros((len(words),2*M))
    for word in words.unbind(1):
        signal=model.signal(word)*(word.abs().amax(1,keepdim=True)>.001)
        z=integrate(z,word,signal)
    return z


def pretrain(model,examples,pad):
    x=events(model,pad,[r[0] for r in examples])
    active=torch.tensor([r[3] for r in examples]).bool()
    t=torch.linspace(0.,1.,POINTS,dtype=torch.float64)
    y=torch.tensor(np.stack([school.demos((j,k),t.numpy()) for _,j,k,g in examples if g]))
    h,pulse,cues=credit(x,active,y)
    model.relevance.weight.copy_(solve(code(h),pulse[:,None]))
    cues.update(high=int((model.signal(h)>.9).sum()),low=int((model.signal(h)<.1).sum()))
    return active,y,representation(model,x),cues


def train(model,pad,visible,memory,mask,paths):
    old=previous(model.core.seed)+list(PRACTICE)
    all_word=torch.cat((contacts(visible),contacts(replay(model,pad,old))))
    member=torch.zeros(len(all_word),1)
    member[:len(mask)]=1.
    eye=model.retina
    eye.admit.weight[:1].copy_(solve(all_word,member))
    eye.admit.weight[1:].copy_(solve(contacts(memory),mask.float()[:,None]))
    phase=clock(torch.linspace(0.,1.,POINTS,dtype=torch.float64)[:,None],model.spectrum.double())
    teacher=solve(phase,paths.transpose(0,1).reshape(POINTS,-1))
    teacher=teacher.reshape(len(paths),3,TERMS).transpose(1,2)
    x=features(memory[mask])
    shape,bias=difference(x[:,:-1],teacher.flatten(1))
    eye.trace.weight.copy_(torch.cat((shape,bias),1))
    predicted=phase.float()@eye.trace(x).reshape(-1,TERMS,3)
    near=(predicted[:,:,:2]-paths[:,:,:2]).norm(dim=2)
    member=eye.admission(visible)[0][:,0]
    acted=eye.admit(contacts(memory))[:,1]
    output=(acted>=.8)&(visible[:,-1]<1.5)&(member>.9)
    return dict(max_position=float(near.max()),mean_position=float(near.mean()),
               ordinary=int(output[mask].sum()),unsafe=int(output[~mask].sum()),
               min_positive=float(acted[mask].min()),max_denial=float(acted[~mask].max()),
               old_routes=int((eye.admit(all_word[len(mask):])[:,0]>.6).sum()),
               old_n=len(old),member=int((member>.9).sum()),
               pressure_errors=int(((paths[:,:,2]>0)!=(predicted[:,:,2]>0)).sum()))


@torch.no_grad()
def run(a):
    started=time.perf_counter()
    school.verify()
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Agreement
    seed=parent.core.seed
    prior=json.loads((ck.locate(a.checkpoint).parent/"agreement.json").read_bytes())
    assert prior["verified"] and prior["sha256"]==fp(a.checkpoint)
    src=ck.source()
    for key in ("agreement","paint_proof","duet","duet_school","fit_relation","weave",
                "coat","well","surround","ink_current","wave_field","contract","paper_window"):
        assert src[key+".py"]==d["sources"][key+".py"],key
    model=(Open if a.open else Content)(seed).eval()
    err=model.load_state_dict(parent.state_dict(),strict=False)
    assert not err.unexpected_keys and set(err.missing_keys)=={
        "retina.trace.weight","retina.admit.weight","relevance.weight"}
    model.core.refresh()
    stage="rehearse_open_input" if a.open else "rehearse_content"
    cfg=io.Config(seed=seed,batch=32,ticks=word_world.FRAMES,device="cpu",stage=stage,horizon=250)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",ridge=RIDGE,
              open=a.open,solves=5,updates=0,points=POINTS,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    pad=w.Pad("cpu")
    groups=[school.practice(seed,j) for j in range(8)]
    examples=sum(groups,[])
    mask,paths,anticipated,cues=pretrain(model,examples,pad)
    print("cue estimate",cues,flush=True)
    reader=stream=None
    seen=[]
    memories=[]
    for j,rows in enumerate(groups):
        before=stream
        origin=school.SCHOOL+seed+1009*j
        reader,stream,page,visible,scores=drawscan(model,pad,rows,origin,before,reader)
        result=model.memory(stream.live)
        difference=float((result-anticipated[j*32:(j+1)*32]).abs().max())
        scores["replay_gap"]=difference
        ck.log(folder/"read.jsonl",scores)
        assert difference<1.e-5,difference
        seen.append(visible)
        memories.append(result)
    fit=train(model,pad,torch.cat(seen),torch.cat(memories),mask,paths)
    for k,v in parent.state_dict().items():
        assert torch.equal(v,model.state_dict()[k]),k
    assert all(torch.isfinite(v).all() for v in model.parameters())
    _,final,screen,x,repeat=drawscan(model,pad,rows,origin,before)
    assert torch.equal(x,seen[-1]) and torch.equal(model.memory(final.live),memories[-1])
    extent=ck.position(cfg,d["step"])
    assert extent==8*word_world.FRAMES
    payload=dict(d,model=model.state_dict(),stamp=cfg.stamp(),config=asdict(cfg),optimizer={},scheduler={},
                 ctx=final._asdict(),scene=screen._asdict(),stream_position=extent,position_schema=2,
                 random=ck.rng("cpu"),traces=info,sources=src)
    pt=write(folder,"u000250",payload)
    restored,saved=assembly.load(pt,"cpu")
    for k in ("ctx","scene","model","random","stream_position"):
        assert ck.differences(payload[k],saved[k])==0.,k
    assert type(restored) is type(model)
    assert ck.differences(restored.state_dict(),model.state_dict())==0.
    ck.record(folder/"content_fit.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
          dimensions=restored.dimensions(restored.initial(1)),train=fit,n=len(mask),cues=cues,
          per_stream=extent,repeat=repeat,seconds=time.perf_counter()-started))
    print(pt,fit,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--open",action="store_true")
    run(p.parse_args())
