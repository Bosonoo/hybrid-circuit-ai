"""Temporal source of evidence, matched to the original 384-name course."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import assembly
import release
import checkpoint as ck
from contract import Config
from core import VOCAB
from fit_mature import parent_check
from seam import Dock
import thread_memory as t
import thread_world as w
from trainer import now
from visit_full import write,fp


from fit_thread import Moment,REG,CHUNK
import trail_memory as z


def survey(seed,folder,teacher,line=False):
    code=z.codebook(seed)
    fitted=Moment(z.FEATURES)
    digest=hashlib.sha256()
    endings=set()
    practice=[]
    check=[]
    for j,(role,size,names,lessons) in enumerate(w.course(),1):
        x,y,ending=w.packet(role,size,lessons)
        endings.update(ending)
        practice.extend(names)
        for a in (x,y):
            digest.update(a.numpy().tobytes())
        trace=torch.zeros(len(names),z.FEATURES)
        for packet,result in zip(x.split(CHUNK,1),y.split(CHUNK,1),strict=True):
            current=z.charge(trace,packet,code,line)
            trace=current[:,-1]
            fitted.add(current,result)
            keep=result>=0
            keep[:,::31]=True
            check.append((current[keep],result[keep]))
        if j%4==0:
            print(j,role,fitted.count,flush=True)
    assert digest.hexdigest()==teacher["sha256"]
    assert len(endings)==1 and len(set(practice))==384
    assert all(fitted.events>0) and fitted.count[1]==2304
    weight,bias,penalty=fitted.solve(True)
    end=torch.zeros(VOCAB)
    end[list(endings)]=1.
    x=torch.cat([a for a,_ in check])
    y=torch.cat([b for _,b in check])
    maximum,chosen=F.linear(x,weight,bias).max(1)
    decision=torch.where(maximum>=.5,chosen,-1)
    panel=[]
    for k in range(-1,2*t.ROWS):
        mid=y==k
        panel.append(dict(contact=k,n=int(mid.sum()),right=int((decision[mid]==k).sum()),
                 partial=int(((maximum[mid]>.45)&(maximum[mid]<.55)).sum()),
                 minimum=float(maximum[mid].min()),maximum=float(maximum[mid].max())))
    proof=dict(sha256=digest.hexdigest(),practice=practice,penalty=penalty,close=sorted(endings),
               background=fitted.count[0],events=fitted.count[1],training_subset=panel)
    ck.record(folder/"practice.json",proof)
    return {"core.ending":end,"core.onset.weight":weight,"core.onset.bias":bias,"core.code":code},proof


def neutral(parent,child):
    zero=torch.zeros(2,1,160)
    raw=parent.initial(2)
    s=child.initial(2)
    assert torch.equal(s.lkey,F.pad(t.extend(raw.lkey),(0,z.FEATURES)))
    a,x,top=parent(zero,raw)
    b,y,q=child(zero,s)
    assert not b.lkey[:,t.PREVIOUS:].any()
    return ck.differences((a,x,top),(b._replace(lkey=b.lkey[:,:t.PREVIOUS]),y,q))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    began=time.perf_counter()
    parent,d=assembly.load(a.checkpoint,"cpu")
    info=parent_check(a.checkpoint,"dock.json")
    seed=parent.core.seed
    assert type(parent) is Dock and info["seed"]==seed
    assert info["stage"]==d["config"]["stage"]=="rehearse_dock"
    kind="trailline" if a.unbroken else "trail"
    cfg=replace(Config(**d["config"]),stage="rehearse_"+kind,device="cpu")
    base=parent_check(a.compare,"thread.json")
    assert base["seed"]==seed and base["source"]==info["sha256"]
    assert base["normalise"] and base["ridge"]==REG and base["sites"]==t.SITES
    teacher=json.loads((ck.locate(a.compare).parent/"practice.json").read_bytes())
    assert teacher["sha256"]==base["teacher"]
    if a.unbroken:
        original=parent_check(a.unbroken,"trail.json")
        assert original["seed"]==seed and original["source"]==info["sha256"]
        assert original["teacher"]==teacher["sha256"] and original["base_sha"]==base["sha256"]
        assert original["keep"]==z.KEEP and original["code_seed"]==2071+seed
        assert release.legacy().dw.encode("\n").tolist()==[0]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=info["sha256"],
        device="cpu",steps=0,solves=1,roles=list(w.ROLES),sampler=w.TRAIN,sites=t.SITES,chunk=CHUNK,
        batch=w.STUDY,ridge=REG,labels="teacher history, onset role and close",usd=0.,os_input=False,
        normalise=True,base=a.compare,divisor=z.FEATURES,base_sha=base["sha256"],
        keep=z.KEEP,wires=z.WIRES,stages=z.CELLS,fixed=z.WIRES*VOCAB,code_seed=2071+seed)
    if a.unbroken:
        meta.update(unbroken=a.unbroken,pair=original["sha256"],per_line=True)
    ck.record(folder/"settings.json",dict(**meta,at=now(),config=asdict(cfg),sources=src))
    fit,proof=survey(seed,folder,teacher,bool(a.unbroken))
    if a.unbroken:
        orig,_=assembly.load(a.unbroken,"cpu")
        assert not orig.core.per_line and torch.equal(orig.core.code,fit["core.code"])
    assert all(proof[k]==teacher[k] for k in ("sha256","practice","events","background","close"))
    assert not (set(fit)&set(d["model"])) and all(torch.isfinite(v).all() for v in fit.values())
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,
                                      assembly=meta,model=dict(d["model"],**fit)))
    net,u=assembly.load(pt,"cpu")
    assert type(net) is (z.LineTrail if a.unbroken else z.Trail) and u["assembly"]==meta
    assert net.core.per_line==bool(a.unbroken)
    assert all(torch.equal(u["model"][k],v) for k,v in d["model"].items())
    gap=neutral(parent.core,net.core)
    assert gap==0.
    dims=net.dimensions(net.initial(1))
    added=dims["additions"]-info["dimensions"]["additions"]
    assert added+meta["fixed"]==sum(k.numel() for k in fit.values())
    assert dims["state"]["charges"]-info["dimensions"]["state"]["charges"]==t.EXTRA+z.FEATURES
    ck.record(folder/(kind+".json"),dict(**meta,verified=True,checkpoint=pt,sha256=fp(pt),
        teacher=proof["sha256"],dimensions=dims,added=added,gap=gap,elapsed=time.perf_counter()-began))
    print(seed,pt,added,t.EXTRA+z.FEATURES,[(r["right"],r["n"]) for r in proof["training_subset"]],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--compare",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--unbroken",help="First TRAIL fit. Clear short trace at valid newlines.")
    run(p.parse_args())
