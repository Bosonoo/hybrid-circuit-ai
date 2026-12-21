"""CAVEATRDESK. Same full intervention as CAVEATDESK with the revised practice course."""
import sys
from pathlib import Path
import argparse

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from caveat_desk import (initial,inputs,sig,read,digest,RECHECK,LOCK,s,VARIANT,SIZE,
      deck,save,prepare,actors,retrieve,attach,invoke,TRIALS,schedule)
from caveatr_fit import folder as study,restore,config as course,verify,VERSIONS


def folder(h,a,i):
    return initial(h,a,i)/"caveatr"


def config(h,a,i):
    p=initial(h,a,i)
    assert inputs(h,a,i)==read(p/"settings.json")
    record=read(p/"result.json")
    assert read(p/"restart.json")==dict(finished=sig(record),j=list(RECHECK))
    assert len(record["records"])==SIZE*3
    q=study(h,i)
    base=course(h,i)
    assert read(q/"settings.json")==base
    assert read(q/"result.json")=={k:sig(verify(q,k,base)) for k in VERSIONS}
    return dict(arm=a,seed=i,previous=digest(p/"result.json"),replay=digest(p/"restart.json"),
            course=sig(base),models=digest(q/"result.json"),gate=s.THRESHOLD,
            actor=VARIANT,source=LOCK,repeat=list(RECHECK),engine=str(torch.__version__),
            code={k:digest(Path(__file__).with_name(k+".py")) for k in ("caveatr_desk","caveatr_fit","caveat_desk",
              "caveat_fit","caveat_cell","faintink_run","faintink_cases","consult_run",
              "selfread_run","relevance_run","inviter_cell","notepad_run","afterimage_cell")})


@torch.inference_mode()
def run(h,a,i,restart=False):
    items,seal=deck()
    assert seal==LOCK
    cfg=config(h,a,i)
    base=read(initial(h,a,i)/"result.json")
    p=folder(h,a,i)
    if restart:
        assert cfg==read(p/"settings.json")
    else:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",cfg)
    location,prior,atlas,_,data,env=prepare(h,a,i)
    assert data==items
    writer=actors(location,prior,env)[VARIANT]
    seen=retrieve(location/"test",writer,atlas,items,inputs(h,a,i))
    fields={k:restore(h,i,k) for k in VERSIONS}
    subject=attach(writer,fields["ordered"])
    assert not hasattr(writer.net,"permission")
    checks=[]
    n=0
    stamp=sig(cfg)
    for j in range(SIZE):
        for q in range(3):
            raw,count=invoke(p,base,writer,subject,fields,atlas,seen,stamp,j,q,restart)
            checks.append(raw)
            n+=count
        if j%4==3:
            print(a,i,j+1,"verify" if restart else "play",n,flush=True)
    info=dict(settings=stamp,records=checks)
    if restart:
        assert read(p/"result.json")==info
        save(p/"restart.json",dict(source=digest(p/"result.json"),verified=n))
    else:
        save(p/"result.json",info)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("h",type=Path)
    q.add_argument("a",choices=s.MODELS)
    q.add_argument("i",type=int,choices=(1,2,3))
    q.add_argument("--restart",action="store_true")
    run(**vars(q.parse_args()))
