"""One residual write lesson. Labels are supplied here, never in the contact rule."""
import argparse
from dataclasses import replace,asdict
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
import accord
from build_lantern import (Salute,compare,ck,ae,parent_check,assembly,release,
                           lesson,Config,now,w,fp,write)
from fit_thread import Moment,CHUNK
import defer_world
from inflect import Inflect,ADDED,K
import trail_memory as z


POSITIVE=("Actually, ","Sorry, ","Wait, ","Correction, ")
NEGATIVE=("Imagine ","Suppose ","Perhaps ","What if ","Pretend ")


def course():
    for role,n,names,lessons in w.course():
        plain,expected,_=w.packet(role,n,lessons)
        yield plain,torch.full_like(expected,-1)
        for form in (0,1):
            for lead in POSITIVE+NEGATIVE:
                line=defer_world.Line("lesson",lead in POSITIVE,"",lead)
                words=defer_world.phrases(line,role,form,names)
                raw=defer_world.encode(["Q: "+q+"\n" for q in words])
                x=torch.stack(raw)
                y=torch.full_like(x,-1)
                if line.true:
                    y[:,-n-3]=w.ROLES.index(role)
                    goal=defer_world.contact(names)[:,0].argmax(-1)
                    assert torch.equal(x[:,-n-2],goal)
                yield x,y


def regions(values,labels):
    rows=[]
    for k in range(K):
        present=values[labels==k].double()
        center=present.mean(0)
        bound=(present-center).norm(dim=1).max()*accord.RATIO+accord.OFFSET
        rows.append(torch.cat((center,bound.view(1))))
    return torch.stack(rows).float()


def lesson_fit(core):
    digest=hashlib.sha256()
    positive=[]
    labels=[]
    stats=Moment(z.FEATURES)
    for x,y in course():
        for item in x,y:
            digest.update(item.numpy().tobytes())
        trace=torch.zeros(len(x),z.FEATURES)
        for item,target in zip(x.split(CHUNK,1),y.split(CHUNK,1),strict=True):
            amplitudes=z.charge(trace,item,core.code,True)
            trace=amplitudes[:,-1].clone()
            stats.add(amplitudes,target)
            use=target>=0
            if use.any():
                positive.append(amplitudes[use])
                labels.append(target[use])
    weights,bias,penalty=stats.solve(True)
    assert weights[K:].count_nonzero()==bias[K:].count_nonzero()==0
    weights,bias=weights[:K].contiguous(),bias[:K].contiguous()
    x,y=torch.cat(positive),torch.cat(labels)
    values=F.linear(x,weights,bias)
    assert stats.count[1]==len(y)==3072
    assert stats.events[:K].tolist()==[512]*K
    limits=regions(values,y)
    params={"core.onset.correct.weight":weights,"core.onset.correct.bias":bias,
            "core.onset.limits":limits}
    assert sum(v.numel() for v in params.values())==ADDED==7674
    proof=dict(events=stats.count[1],counts=stats.events[:K].tolist(),background=stats.count[0],
               penalty=penalty,digest=digest.hexdigest(),practice=384,
               right=int(((values.argmax(1)==y)&(values.amax(1)>=.55)).sum()),
               radius=limits[:,-1].tolist(),peak=float(values.amax(1).min()))
    return params,proof


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    source=parent_check(a.checkpoint,"greet.json")
    original=lesson(source,parent_check)
    net,d=assembly.load(a.checkpoint,"cpu")
    seed=source["seed"]
    assert net.core.seed==original["seed"]==seed and type(net) is Salute
    folder=ck.private(a.name)
    if a.verify_existing:
        assert (folder/"deploy.pt").is_file() and (folder/"fixture.json").is_file()
        assert not (folder/"inflect.json").exists()
    else:
        folder.mkdir(exist_ok=False)
    cfg=replace(Config(**d["config"]),stage="rehearse_inflect")
    meta=dict(seed=seed,stage=cfg.stage,source=source["sha256"],checkpoint_parent=a.checkpoint,
        thresholds=source["thresholds"],device="cpu",added=ADDED,updates=0,solves=1,os_input=False,usd=0.)
    if a.verify_existing:
        before=json.loads((folder/"settings.json").read_bytes())
        assert all(before[k]==v for k,v in meta.items())
        assert before["positive"]==list(POSITIVE) and before["negative"]==list(NEGATIVE)
    else:
        ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source(),positive=POSITIVE,negative=NEGATIVE))
    start=time.perf_counter()
    params,proof=lesson_fit(net.core)
    assert not set(params)&set(d["model"])
    print("trained",seed,proof,flush=True)
    parameters={**d["model"],**params}
    path=(a.name+"/deploy.pt") if a.verify_existing else write(folder,"deploy",dict(
        d,config=asdict(cfg),stamp=cfg.stamp(),model=parameters))
    learned,_=assembly.load(path,"cpu")
    assert type(learned) is Inflect
    assert ck.differences(parameters,learned.state_dict())==0.
    # Intervene only in the reload and require byte-identical neutral and masked steps.
    moved=dict(learned.named_parameters())
    for k in params:
        moved[k].zero_()
    check=compare(net,learned)
    for k,v in params.items():
        moved[k].copy_(v)
    assert ck.differences(parameters,learned.state_dict())==0.
    rows=ae.fixtures(learned,seed,a.checkpoint)
    if a.verify_existing:
        assert json.loads((folder/"fixture.json").read_bytes())==rows
    else:
        ck.record(folder/"fixture.json",rows)
    output=dict(**meta,checkpoint=path,sha256=fp(path),verified=True,check=check,training=proof,
            dimensions=learned.dimensions(learned.initial(1)),seconds=time.perf_counter()-start,
            legacy=sum(r["said"]==r["wanted"] for r in rows),lost=sum(r["loss"] for r in rows))
    print("dimensions",output["dimensions"]["trainable"],output["dimensions"]["additions"],flush=True)
    assert lesson(output,parent_check)==original
    if a.verify_existing:
        ck.record(folder/"verification.json",dict(stamp=now(),sources=ck.source(),training_repeat_gap=0.,
                                                    original_file_unchanged=fp(path)))
    ck.record(folder/"inflect.json",output)
    print("legacy",seed,output["legacy"],output["lost"],round(output["seconds"],2))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--verify-existing",action="store_true")
    run(cli.parse_args())
