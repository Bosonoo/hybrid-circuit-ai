"""Learn support on the same 2,304 positive onset examples, then freeze."""
import argparse
from dataclasses import asdict,replace
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
from fit_thread import CHUNK
import thread_world as w
from trainer import now
from visit_full import fp,write
import accord as a


def training(core,proof):
    dig=hashlib.sha256()
    positive=[]
    labels=[]
    for role,size,_,lessons in w.course():
        x,y,_=w.packet(role,size,lessons)
        for item in (x,y):
            dig.update(item.numpy().tobytes())
        trace=torch.zeros(len(x),a.z.FEATURES)
        for packet,target in zip(x.split(CHUNK,1),y.split(CHUNK,1),strict=True):
            signals=a.z.charge(trace,packet,core.code,True)
            trace=signals[:,-1].clone()
            select=target>=0
            if select.any():
                positive.append(core.onset(signals[select]))
                labels.append(target[select])
    assert dig.hexdigest()==proof
    example,gold=torch.cat(positive),torch.cat(labels)
    assert len(gold)==2304 and torch.isfinite(example).all()
    return example,gold


@torch.no_grad()
def run(args):
    t=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source=parent_check(args.checkpoint,"deferafter_late.json")
    root=parent_check(source["parent"],"trailline.json")
    assert root["sha256"]==source["source"]
    parent,data=assembly.load(args.checkpoint,"cpu")
    seed=parent.core.seed
    assert seed==root["seed"]==source["seed"] and type(parent) is a.da.After
    assert source["stage"]==data["config"]["stage"]=="rehearse_deferafter_late"
    folder=ck.private(args.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=seed,parent=args.checkpoint,source=source["sha256"],dock=root["checkpoint_parent"],
         dock_sha=root["source"],trailline=root["sha256"],teacher=root["teacher"],sampler=w.TRAIN,
         device="cpu",usd=0.,os_input=False,updates=0,sites=a.t.SITES,roles=w.ROLES,ratio=a.RATIO,
         offset=a.OFFSET,practice=384,positive=2304,labels="practice onset and role")
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src))
    values,gold=training(parent.core,root["teacher"])
    peak,choice=values.max(1)
    results=[]
    for method,cls in a.CHOICES.items():
        reference=a.centres(values,gold,method)
        tag="accord_"+method
        config=replace(Config(**data["config"]),stage="rehearse_"+tag)
        parameters=dict(data["model"])
        assert "core.onset.reference" not in parameters
        parameters["core.onset.reference"]=reference
        properties=dict(**meta,method=method,stage=config.stage,additional=reference.numel())
        path=write(folder,tag,dict(data,model=parameters,config=asdict(config),stamp=config.stamp(),
                                 assembly=properties,sources=src))
        net,saved=assembly.load(path,"cpu")
        assert type(net) is cls and net.method==method
        assert saved["assembly"]==properties and ck.differences(net.state_dict(),parameters)==0.
        assert all(torch.equal(v,saved["model"][k]) for k,v in data["model"].items())
        dims=net.dimensions(net.initial(1))
        assert dims["additions"]==source["dimensions"]["additions"]+reference.numel()
        assert dims["state"]==source["dimensions"]["state"]
        fired=net.core.onset.supported(values)
        correct=(choice==gold)&(peak>.45)
        record=dict(**properties,checkpoint=path,sha256=fp(path),dimensions=dims,verified=True,
             accepted=int(fired.sum()),first=int(correct.sum()),kept=int((correct&fired).sum()),
             minimum=float(peak.min()),maximum=float(peak.max()),radii=reference[:,-1].tolist())
        ck.record(folder/(tag+".json"),record)
        results.append(record)
        print(method,reference.numel(),record["first"],record["kept"],flush=True)
    ck.record(folder/"fit.json",dict(**meta,arms=results,seconds=time.perf_counter()-t))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
