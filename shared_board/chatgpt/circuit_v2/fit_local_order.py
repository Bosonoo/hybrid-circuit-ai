"""One frozen listener change with the original training exposures."""
import argparse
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
from fit_say import (Comparator,FROZEN,Sentence,cases,detail,gate,predictions,
                    stimuli,nearest,confidence)
from independent import Independent
from local_order import Deliberate,sketch,connection,BASIS,restrict
import say_challenge
import say_school
from speak_light import NEURONS
from trainer import now
from visit_full import fp,read,write


CHALLENGE="ff1011920743aa07af60dd5c5c337d2e03d22761489ba7d171770b3479ff58ab"


def load(model,pt,seed,digest,method):
    folder=ck.locate(pt).parent
    fit=json.loads((folder/"say_fit.json").read_bytes())
    assert fit["seed"]==seed and fit["cases"]==FROZEN and fit["method"]==method
    assert fit["digest"]==digest and fit["checkpoints"][-1]["sha256"]==fp(pt)
    z=read(pt,"cpu")
    assert z["step"]==600 and z["stamp"]==fit["stamp"] and z["source"]==digest
    model.load_state_dict(z["state"])
    model.eval()
    return fit


def teach(local,z):
    b=sketch(z.drive)
    a=F.pad(b[:,:-1],(0,0,1,0))
    events=connection(a,b)
    ranks=[]
    for j in (0,1):
        mask=(z.label==j+1)[:,None]&(torch.arange(b.shape[1])[None,:]<z.length[:,None])
        signals=events[mask].double()
        _,s,v=torch.linalg.svd(signals,full_matrices=False)
        rank=int((s>1.e-5).sum())
        assert 0<rank<=BASIS
        local.directions[j,:rank].copy_(v[:rank].float())
        ranks.append(rank)
    return ranks


def trace(local,z):
    buf=z.drive.new_zeros(len(z.drive),NEURONS)
    for i,x in enumerate(z.drive.unbind(1)):
        buf=torch.where((i<z.length)[:,None],local(x,buf),buf)
    return buf


def apply(picks,buf):
    groups=F.one_hot(picks,5)[:,:4].bool()
    yes=restrict(groups,buf)
    return torch.where(yes.any(1),yes.long().argmax(1),4)


def compare(net,rival,data,sets,refs):
    scores={k:{} for k in ("circuit","gru","fixed","nearest","circuit_order","gru_order")}
    for stage,rows in data.items():
        z=sets[stage]
        buf=trace(net.joined,z)
        for kind,model in (("circuit",net.sentence),("gru",rival)):
            picks,p=predictions(model,z)
            scores[kind][stage]=detail(rows,z,picks,p)
            if stage in FROZEN:
                old=refs[kind]["scores"][kind][stage]
                assert old==scores[kind][stage],(kind,stage)
            after=apply(picks,buf)
            assert torch.all((after==picks)|(after==4))
            scores[kind+"_order"][stage]=detail(rows,z,after,p)
        old,_=confidence(z.trace,net.turn_basis)
        original=torch.where(old.any(1),old.long().argmax(1),4)
        scores["fixed"][stage]=detail(rows,z,original)
        scores["nearest"][stage]=detail(rows,z,nearest(sets["train"],z))
    return scores


@torch.no_grad()
def run(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Independent
    seed=parent.core.seed
    digest=fp(a.checkpoint)
    sources=ck.source()
    for k in ("recital","pending","witness","independent","speak_light"):
        assert sources[k+".py"]==d["sources"][k+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_deliberate")
    net=Deliberate(seed).eval()
    missing,extra=net.load_state_dict(parent.state_dict(),strict=False)
    assert not extra and all(k.startswith(("sentence.","joined.")) for k in missing)
    net.core.refresh()
    rival=Comparator()
    refs={kind:load(m,pt,seed,digest,kind) for kind,m,pt in
        (("circuit",net.sentence,a.circuit),("gru",rival,a.gru))}
    assert refs["circuit"]["plan"]==refs["gru"]["plan"]
    data=cases()
    data["clash"]=say_challenge.build()
    assert say_school.fingerprint(data["clash"])==CHALLENGE
    sets=stimuli(parent,data)
    ranks=teach(net.joined,sets["train"])
    result=compare(net,rival,data,sets,refs)
    eligible={k:gate(v) for k,v in result.items()}
    info=dict(seed=seed,stage=cfg.stage,parent=a.checkpoint,digest=digest,circuit=a.circuit,
              contact=fp(a.circuit),compared=a.gru,control=fp(a.gru),updates=0,solves=2,
              fit_steps=600,device="cpu",privileged=True,challenge=CHALLENGE,os_input=False,usd=0)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,sources=sources,at=now(),config=asdict(cfg)))
    record=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=sources,traces=info)
    pt=write(folder,"u000600",record)
    after,f=assembly.load(pt,"cpu")
    assert type(after) is Deliberate and ck.differences(f["model"],net.state_dict())==0.
    assert ck.differences(after.initial(2),parent.initial(2))==0.
    for k,v in d["model"].items():
        assert torch.equal(v,f["model"][k])
    for k in ("ctx","scene","random","stream_position","optimizer","scheduler"):
        assert ck.differences(f[k],d[k])==0.
    ck.record(folder/"order_support.json",dict(**info,sha256=fp(pt),verified=True,checkpoint=pt,
              dimensions=after.dimensions(after.initial(1)),ranks=ranks,scores=result,passes=eligible))
    print(pt,ranks,eligible)
    for k in ("circuit_order","gru_order"):
        print(k,[(q,u["complete"],u["wrong_release"]) for q,u in result[k].items()],
              result[k]["combine"]["errors"][:2],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--circuit",required=True)
    p.add_argument("--gru",required=True)
    run(p.parse_args())
