"""Rerun CONSULT on the same physical histories with the new paired course."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from consultr_fit import (MODELS,METHODS,SEAL,folder,prepare,deploy,save,read,digest,sig)
from consult_run import (archive,VIEWS,THRESHOLD,visit,sources as old_sources,restore,first,
                         perturb,fingerprint)


def sources():
    return {**old_sources(),**{s:digest(Path(__file__).with_name(s+".py")) for s in
       ("consultr_run","consultr_fit","consultr_cases","consultr_practice")}}


def verified(root,arm,i,method):
    here,device,bank,settings,_,names,familiar=prepare(root,arm,i)
    actor,result=deploy(device,here,settings,method)
    past=archive(root,arm,i)
    mark=read(past/"written.json")
    assert mark["cfg"]==settings["past"]
    fit=read(here/"trained.json")
    assert fit["params"]==sig(settings) and fit["fits"][method]==sig(result)
    setup=dict(seed=i,arm=arm,method=method,parent=sig(settings),study=SEAL,
               frozen=result["weights"],training=digest(here/"trained.json"),
               earlier=digest(past/"written.json"),threshold=THRESHOLD,code=sources())
    out=here/method/"desk"
    out.mkdir(exist_ok=True)
    save(out/"settings.json",setup)
    return out,past,actor,bank,setup,dict(names=names,familiar=familiar)


def run(root,arm,i,method):
    out,prior,actor,bank,cfg,samples=verified(root,arm,i,method)
    receipts={}
    for stage in VIEWS:
        (out/stage).mkdir(exist_ok=True)
        for d in samples[stage]:
            receipts[stage+str(d["index"])]=visit(out,prior,actor,bank,cfg,stage,d)
        print(arm,i,method,stage,len(receipts),flush=True)
    save(out/"result.json",dict(settings=sig(cfg),proof=receipts))


def check(root,arm,i,method):
    out,prior,actor,bank,cfg,samples=verified(root,arm,i,method)
    mark=read(out/"result.json")
    assert mark["settings"]==sig(cfg)
    receipt={}
    for stage in VIEWS:
        for record0 in samples[stage]:
            j=record0["index"]
            file=out/stage/("visit%02d.json"%j)
            assert digest(file)==mark["proof"][stage+str(j)]
            report=read(file)
            old,word=restore(prior,stage,j)
            if old is None:
                continue
            for role in ("quiet","read"):
                v=first(actor,bank,record0,old,word,role)
                assert v.light.tolist()==report["entries"][role]["initial"]
            if stage=="names":
                doc=dict(record0,check=record0["query"])
                tests={"normal":old,"erased":perturb(old,None,"erased")}
                mate,other=restore(prior,stage,j^1)
                if mate:
                    tests["half"]=perturb(old,mate,"half")
                for k,w in tests.items():
                    snap=first(actor,bank,doc,w,word,"check")
                    assert snap.first==report["evidence"][k]["choice"]
                    assert fingerprint(snap.page)==report["evidence"][k]["check"]
                    assert snap.light.tolist()==report["entries"][k]["initial"]
            receipt[stage+str(j)]=digest(file)
    save(out/"restart.json",dict(result=digest(out/"result.json"),count=len(receipt),proof=sig(receipt)))
    print(method,"restored",len(receipt),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("method",choices=METHODS)
    cli.add_argument("operation",choices=("live","check"))
    a=cli.parse_args()
    with torch.inference_mode():
        (run if a.operation=="live" else check)(a.root,a.arm,a.seed,a.method)
