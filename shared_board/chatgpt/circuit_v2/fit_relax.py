"""Calibrate one conductance on saved CASE practice contexts and no evaluation examples."""
import argparse
from dataclasses import replace,asdict
import math
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from build_lantern import ae,assembly,ck,compare,Config,parent_check,release,Salute,now,fp,write
import contract as io
from fit_caser import edges,rank,fc,symbols
from folio_origin import lesson
from relax import Relax,coupling

TARGET=.10
LIMIT=12.


def estimate(values):
    assert values.numel()>0 and torch.isfinite(values).all()
    return min(LIMIT,max(0.,values.max().item()-math.log(TARGET/(1.-TARGET))))


def table(net,examples):
    v,focus,body,held=examples
    pad=fc.pp.Pad("cpu")
    items=[]
    for col,c in enumerate(symbols()[1:],1):
        ids=torch.full((len(v),),ord(c)-32,dtype=torch.long)
        raw=torch.cat((focus,net.articulate.weight[:,col].expand(len(v),-1),body),1)
        key,mods=fc.targets(pad,held,ids)
        # A label audit independent of the fitted scalar.
        action=coupling(raw)
        assert torch.equal(action,held[:,:io.K].amax(1)*held[:,io.K])
        assert (mods[action>.5,0]==0.).all()
        scores=net.key_logits(v,raw)
        items.append((scores,action,key,mods))
    x,q,task,want=(torch.cat(z) for z in zip(*items,strict=True))
    return x,q,held.repeat(len(items),1),task,want


def train(net,examples):
    raw,q,held,key,mods=table(net,examples)
    j=io.K+1
    measured=raw[q>.5,j]
    gain=estimate(measured)
    # Same mathematical action as Relax on the previously recorded inputs.
    out=raw.clone()
    out[:,j]-=gain*q
    before=edges(raw,held,key,mods)
    after=edges(out,held,key,mods)
    original=rank(before,before)
    fitted=rank(after,before)
    assert fitted["ok"] and not fitted["broken"] and original["key"]==fitted["key"]
    assert torch.equal(out[q<.5],raw[q<.5])
    return dict(gain=gain,contexts=len(examples[0]),examples=len(raw),held=len(measured),
           maximum=measured.max().item(),residual=float((measured-gain).sigmoid().max()),
           initial=original,final=fitted)


def replay(net,learned,examples):
    # Re-evaluate all decisions from the saved, reloaded model.
    x,q,h,k,u=table(net,examples)
    y,r,g,a,b=table(learned,examples)
    for c,d in ((q,r),(h,g),(k,a),(u,b)):
        assert torch.equal(c,d)
    j=io.K+1
    assert torch.equal(x[:,:j],y[:,:j]) and torch.equal(x[:,j+1:],y[:,j+1:])
    assert torch.equal(x[q==0],y[q==0])
    assert torch.equal(y[:,j],x[:,j]-learned.release_gain*q)
    v,focus,body,_=examples
    dark=torch.cat((focus*0.,focus.repeat(1,2)*0.,body),1)
    ref=net.key_logits(v,dark)
    new=learned.key_logits(v,dark)
    assert not (new[:,j]>ref[:,j]).any()
    assert not (new[:,j].sigmoid()>.35).any()
    return rank(edges(y,g,a,b),edges(x,h,k,u))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    source=parent_check(a.checkpoint,"greet.json")
    case=lesson(source,parent_check)
    net,d=assembly.load(a.checkpoint,"cpu")
    seed=source["seed"]
    assert net.core.seed==case["seed"]==seed and type(net) is Salute
    saved=ck.read(Path(case["checkpoint"]).parent/"u000256.pt")
    assert saved["step"]==256 and saved["assembly"]["source"]==case["source"]
    examples=saved["examples"]
    assert all(len(x)==case["exemplars"] for x in examples)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(Config(**d["config"]),stage="rehearse_relax")
    meta=dict(seed=seed,stage=cfg.stage,source=source["sha256"],checkpoint_parent=a.checkpoint,
           case=case["sha256"],thresholds=source["thresholds"],device="cpu",target=TARGET,cap=LIMIT,
           added=1,updates=0,solves=1,os_input=False,usd=0.)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    start=time.perf_counter()
    stats=train(net,examples)
    parameters=dict(d["model"],release_gain=torch.tensor(stats["gain"]))
    path=write(folder,"deploy",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=parameters))
    learned,_=assembly.load(path,"cpu")
    assert type(learned) is Relax
    assert ck.differences(parameters,learned.state_dict())==0.
    assert replay(net,learned,examples)==stats["final"]
    check=compare(net,learned)
    rows=ae.fixtures(learned,seed,a.checkpoint)
    ck.record(folder/"fixture.json",rows)
    output=dict(**meta,checkpoint=path,sha256=fp(path),verified=True,check=check,stats=stats,
                 dimensions=learned.dimensions(learned.initial(1)),seconds=time.perf_counter()-start,
                 legacy=sum(r["said"]==r["wanted"] for r in rows),lost=sum(r["loss"] for r in rows))
    assert lesson(output,parent_check)==case
    ck.record(folder/"relax.json",output)
    print(seed,stats,output["legacy"],output["lost"],round(output["seconds"],2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
