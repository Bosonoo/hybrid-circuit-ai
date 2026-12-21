"""CONSULTR. Preserve weight initialisation and minibatch order, change only practice histories."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from consult_fit import (config,previous,cases,SEAL,save,sig,MODELS,METHODS,read,deploy,train,
                         digest,atomic,proof,raw_weights,folder as prior)
from consultr_practice import examples
from consultr_cases import panel

REV="3f2c7f6e469912fd105159f7473cdceb88aa5203ef3b169e6788ac7efda7a647"


def folder(root,arm,i):
    return root/("v2consultr"+arm+str(i))


def prepare(root,arm,seed):
    _,actor,bank,cfg,_=previous(root,arm,seed)
    _,names,old,layout=cases()
    training,_,stamp=panel()
    assert sig(layout)==SEAL and stamp==REV
    out=folder(root,arm,seed)
    out.mkdir(exist_ok=True)
    params=config(cfg,seed,arm)
    base=prior(root,arm,seed)
    assert params==read(base/"settings.json")
    params.update(revision=REV,comparison=digest(base/"trained.json"))
    params["code"].update({k:digest(Path(__file__).with_name(k+".py"))
                      for k in ("consultr_cases","consultr_practice","consultr_fit")})
    save(out/"settings.json",params)
    return out,actor,bank,params,training,names,old


def run(root,arm,i):
    out,actor,bank,cfg,training,_,_=prepare(root,arm,i)
    if (out/"trained.json").exists():
        for m in METHODS:
            deploy(actor,out,cfg,m)
        return
    before=raw_weights(actor.net.region)
    start=time.monotonic()
    data_path=out/"observations.pt"
    proof_path=out/"practice.json"
    if not data_path.exists():
        with torch.inference_mode():
            data,counts=examples(actor,bank,training)
            elapsed=time.monotonic()-start
            atomic(data_path,lambda p:torch.save(dict(cfg=sig(cfg),data=data,counts=counts,elapsed=elapsed),p))
    current=torch.load(data_path,map_location="cpu",weights_only=True)
    assert current["cfg"]==sig(cfg)
    data=current["data"]
    info=dict(cfg=sig(cfg),tape=digest(data_path),hashes=list(map(proof,data)),counts=current["counts"],
           seconds=current["elapsed"],lessons=sig(training))
    save(proof_path,info)
    print(arm,i,"evidence",round(info["seconds"],1),flush=True)
    comparison=torch.load(prior(root,arm,i)/"observations.pt",map_location="cpu",weights_only=True)
    for x,y in zip(data,comparison["data"],strict=True):
        # Two seven-action openings, then eight decisions per member.
        a=x.reshape(len(training)//2,30,-1)
        b=y.reshape(len(training)//2,30,-1)
        assert torch.equal(a[:,:14],b[:,:14])
        for j in (14,22):
            assert torch.equal(a[:,j:j+2],b[:,j:j+2])
            assert torch.equal(a[:,j+2:j+4],b[:,j+4:j+6])
    fits={}
    for m in METHODS[::1 if i%2 else -1]:
        fits[m]=sig(train(out,cfg,m,data))
    assert raw_weights(actor.net.region)==before
    save(out/"trained.json",dict(params=sig(cfg),fits=fits,study=digest(proof_path)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    r=cli.parse_args()
    run(r.root,r.arm,r.seed)
