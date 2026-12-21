"""CODAR. Reuse the entire original simulator and branch every achieved opening."""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from codar_fit import (MODELS,ARMS,restore,absolute,SEAL,sig,digest,read,save,location)
from codar_cases import material,COUNTS
from coda_run import (start,run_visit,old_control,verify,configuration as old_config)


def configuration(base,fit,lesson,legacy=False):
    d=old_config(base,fit,lesson)
    d.update(legacy=int(legacy),seal=SEAL,stages={"five":12} if legacy else COUNTS)
    d["code"].update({k:digest(Path(__file__).with_name(k+".py"))
                      for k in ("codar_cases","codar_fit","codar_run")})
    return d


@torch.no_grad()
def run(h,arm,i,lesson,test,legacy=False):
    if legacy:
        _,actor,bank,base,fit,_,_=absolute(h,arm,i,lesson)
        exam,_,_,stamp=material(h)
        assert sig(stamp)==SEAL
        tests,old={"five":exam["five"]},[]
        out=location(h,arm,i)/lesson/"legacy"
    else:
        home,actor,bank,base,fit,tests,old=restore(h,arm,i,lesson)
        out=home/"desk"
    out.mkdir(exist_ok=True,parents=True)
    cfg=configuration(base,fit,lesson,legacy)
    save(out/"settings.json",cfg)
    proof={}
    if test:
        prior=read(out/"result.json")
        assert prior["settings"]==sig(cfg)
        for stage,rows in tests.items():
            for j,r in enumerate(rows):
                rec=verify(out/stage,cfg,actor,bank,r)
                assert rec["turn"]==prior["proof"][stage+str(j)]
                proof[stage+str(j)]=rec
        save(out/"restart.json",dict(settings=sig(cfg),result=digest(out/"result.json"),proof=proof))
        print(arm,i,lesson,"restart",len(proof),sum(v["repeated"] for v in proof.values()),flush=True)
        return
    for stage,rows in tests.items():
        p=out/stage
        p.mkdir(exist_ok=True)
        for r in rows:
            start(p,actor,bank,r,cfg)
        print(arm,i,lesson,stage,"starts",sum(read(f)["correct"] for f in p.glob("first*.json")),flush=True)
        for j in range(len(rows)):
            proof[stage+str(j)]=run_visit(p,actor,bank,cfg,rows,j)
            if j%6==5:
                print(arm,i,lesson,stage,j+1,flush=True)
    p=out/"earlier"
    p.mkdir(exist_ok=True)
    for j,r in enumerate(old):
        proof["old"+str(j)]=old_control(p,actor,bank,cfg,r)
    save(out/"result.json",dict(settings=sig(cfg),proof=proof))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("lesson",choices=ARMS)
    cli.add_argument("--restart",action="store_true")
    cli.add_argument("--legacy",action="store_true")
    a=cli.parse_args()
    run(a.root,a.arm,a.seed,a.lesson,a.restart,a.legacy)
