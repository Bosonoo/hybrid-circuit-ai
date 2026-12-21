"""Same-history old and revised voltage scales. Paired views and held choices."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from earmarkr_fit import (LOCK,actors,settings,folder,digest,sig,read,save,old,MODELS,
                         check,ARMS,attach,assign,raw_weights)
from earmarkr_cases import TRIALS,VARIANTS,VERSIONS,course
from earmark_run import config as initial,ask,prepare,THRESHOLD,TEMPERATURE

PANELS=("original","additional")


def config(h,a,i):
    parent=old.folder(h,a,i)/"answers"
    cfg=initial(h,a,i)
    assert read(parent/"settings.json")==cfg and read(parent/"result.json")["stamp"]==sig(cfg)
    model=folder(h,a,i)
    sel=settings(h,a,i)
    assert sel==read(model/"settings.json")
    return dict(arm=a,seed=i,earlier=digest(parent/"result.json"),original=sig(cfg),
      challenge=LOCK,parameters=digest(model/"result.json"),course=sig(sel),
      temperature=TEMPERATURE,gate=THRESHOLD,engine=str(torch.__version__),
      sources={j:digest(Path(__file__).with_name(j+".py")) for j in (
         "earmarkr_run","earmarkr_fit","earmarkr_cases","earmark_run",
         "earmark_fit","earmark_cell","surpriser_cell","surprise_run","notepad_course","ownvoice_run")})


def group(h,a,i):
    models,atlas,cfg=actors(h,a,i)
    p=old.folder(h,a,i)
    first=read(p/"settings.json")
    control=dict(parent=models["parent"])
    for k in ARMS:
        record=check(p,k,first)
        net,_=old.start(i)
        assign(p/k/"parameters.f32",net)
        assert raw_weights(net)==record["parameters"]
        control[k]=attach(models["parent"],net,k=="linked")
        if k=="linked":
            control["cut"]=attach(models["parent"],net,False)
    for model in (control,models):
        assert set(model)==set(VARIANTS)
    return dict(old=control,rms=models),atlas


def prepared_before(path,j,r,stamp):
    q=path/("case%02d.json"%j)
    assert digest(q)==read(path/"result.json")["reports"][j]
    x=read(q)
    assert (x["j"],x["source"],x["stamp"])==(j,sig(r),stamp)
    return x


@torch.no_grad()
def run(h,a,i):
    cfg=config(h,a,i)
    nets,atlas=group(h,a,i)
    _,u,v,key=course(h)
    assert key==LOCK and len(u)==len(v)==TRIALS
    p=folder(h,a,i)/"exam"
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    checksum=sig(cfg)
    base=old.folder(h,a,i)/"answers"
    for t,panel in enumerate(PANELS):
        dest=p/panel
        dest.mkdir(exist_ok=True)
        receipts=[]
        for j,r in enumerate((u,v)[t]):
            path=dest/("case%02d.json"%j)
            d=TRIALS*t+j
            if not path.exists():
                now=time.monotonic()
                starts,opening=prepare(nets["rms"],atlas,r,i,d)
                records={}
                for version in VERSIONS:
                    if t==0 and version=="old":
                        before=prepared_before(base,j,r,cfg["original"])
                        assert before["opening"]==opening
                        records[version]=before["samples"]
                    else:
                        records[version]=[ask(nets[version],atlas,r,starts[b],starts[1-b]) for b in (0,1)]
                for b in (0,1):
                    x=records["old"][b]
                    y=records["rms"][b]
                    assert x["first"]==starts[b][-1]==y["first"] and x["models"]["parent"]==y["models"]["parent"]
                    for z in ("interrupted","view","corrected"):
                        assert x[z]==y[z]
                save(path,dict(stamp=checksum,j=j,index=d,panel=panel,source=sig(r),opening=opening,
                                variants=records,seconds=time.monotonic()-now))
            data=read(path)
            assert (data["j"],data["stamp"],data["source"],data["index"])==(j,checksum,sig(r),d)
            receipts.append(digest(path))
            if j%4==3:
                print(a,i,panel,j+1,flush=True)
        save(dest/"result.json",dict(stamp=checksum,reports=receipts))
    save(p/"result.json",dict(stamp=checksum,sets=[digest(p/name/"result.json") for name in PANELS]))


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("h",type=Path)
    q.add_argument("a",choices=MODELS)
    q.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(q.parse_args()))
