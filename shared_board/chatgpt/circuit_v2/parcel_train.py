"""Fit PARCEL, score only the last update. All targets arrive at end of history."""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from parcel_cell import Parcel,FORMS
    from parcel_world import mark
else:
    from .parcel_cell import Parcel,FORMS
    from .parcel_world import mark


def check_temperature():
    def heat():
        v=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],
                                  text=True,timeout=15)
        return max(int(i) for i in v.splitlines())
    temp=heat()
    if temp>=79:
        print("cooling",temp,flush=True)
        for _ in range(30):
            time.sleep(6)
            if heat()<=73:
                break
        else:
            raise RuntimeError("temperature")
    return temp


def setup(seed):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def material(school,meta):
    with np.load(school/("stage"+str(meta["n"])+".npz"),allow_pickle=False) as z:
        x,y=z["x"],z["y"]
    assert all(mark(a)==meta[k] for a,k in ((x,"x"),(y,"y")))
    return torch.from_numpy(x),torch.from_numpy(y)


def iterate(net,opt,x,y):
    opt.zero_grad(set_to_none=True)
    outputs=net(x)
    loss=F.cross_entropy(outputs.reshape(-1,26),y.long().reshape(-1))
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    with torch.no_grad():
        hit=(outputs.argmax(-1)==y).all(-1).float().mean()
        return torch.stack([loss.detach(),norm,hit])


def chunk(net,opt,stream,records,device,graph,guard,offset,report):
    x,y=(z.to(device) for z in stream)
    buf=torch.zeros((len(x),3),device=device)
    live=None
    since=time.perf_counter()
    for j in range(len(x)):
        step=offset+j
        if graph and j>=3:
            if live is None:
                bx=x[j].clone()
                by=y[j].clone()
                live=torch.cuda.CUDAGraph()
                with torch.cuda.graph(live,stream=torch.cuda.current_stream()):
                    score=iterate(net,opt,bx,by)
            bx.copy_(x[j])
            by.copy_(y[j])
            live.replay()
        else:
            score=iterate(net,opt,x[j],y[j])
        buf[j].copy_(score)
        if j in (0,3) or step%100==0 or j==len(x)-1:
            sample=buf[:j+1].cpu()
            updates=int(next(iter(opt.state.values()))["step"].item())
            assert updates==step and torch.isfinite(sample).all(),(step,updates)
            heat=check_temperature() if guard and (j==0 or step%100==0 or j==len(x)-1) else 0
            rec=dict(step=step,examples=64*step,n=x.shape[2],
                     loss=sample[-100:,0].mean().item(),gradient=sample[-100:,1].max().item(),
                     names=sample[-100:,2].mean().item(),temperature=heat,
                     phase_seconds=time.perf_counter()-since)
            records.append(rec)
            if (step%500==0 or step==1 or j==len(x)-1):
                print(step,round(rec["loss"],4),round(rec["names"],4),heat,round(rec["phase_seconds"],2),flush=True)
    report.extend(buf.cpu().tolist())


def fit(root,form,seed,device="cuda",graph=True,guard=True,pilot=False,resume=0):
    assert not graph or device=="cuda"
    setup(seed)
    paths=root/("v2parcelschool"+str(seed))
    manifest=json.loads((paths/"cases.json").read_text())
    d=root/(("v2parcelcheck" if pilot else "v2parcel")+form.lower()+str(seed))
    d.mkdir(exist_ok=bool(resume))
    net=Parcel(form).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.0025,capturable=graph,foreach=graph)
    config=dict(form=form,seed=seed,device=device,graph=graph,guard=guard,pilot=pilot,
                params=sum(p.numel() for p in net.parameters()),width=net.width,bank=0 if net.plain else 6144,
                rate=.0025,batch=64,clip=1.,optimizer="Adam",steps=36 if pilot else 2400,school=manifest,
                code={p.name:mark(np.frombuffer(p.read_bytes(),np.uint8))
                      for p in Path(__file__).parent.glob("parcel_*.py") if p.stem in ("parcel_cell","parcel_train")})
    records=[]
    report=[]
    if resume:
        packet=torch.load(d/("u"+str(resume)+".pt"),map_location=device,weights_only=True)
        assert packet["config"]==config and packet["through"]==resume
        net.load_state_dict(packet["net"])
        opt.load_state_dict(packet["optimizer"])
        records=packet["records"]
        report=packet["report"]
    else:
        with (d/"settings.json").open("x") as f:
            json.dump(config,f)
    started=time.perf_counter()
    print("start",form,seed,config["params"],net.width,flush=True)
    for stage in manifest["stages"]:
        if stage["end"]<=resume:
            continue
        assert stage["start"]==len(report)+1
        stream=material(paths,stage)
        if pilot:
            stream=tuple(q[:36] for q in stream)
        chunk(net,opt,stream,records,device,graph,guard,stage["start"],report)
        del stream
        through=len(report)
        assert through==(36 if pilot else stage["end"])
        with (d/("u"+str(through)+".pt")).open("xb") as f:
            torch.save(dict(config=config,net=net.state_dict(),optimizer=opt.state_dict(),
                            through=through,records=records,report=report),f)
        if pilot:
            break
    assert len(report)==config["steps"]
    rec=dict(settings=config,records=records,updates=len(report),resume=resume,
             elapsed=time.perf_counter()-started,
             optimization_seconds=sum(t["phase_seconds"] for t in records if t["step"] in (36,500,1200,2400)))
    with (d/"training.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["loss","gradient","names"])
        w.writerows(report)
    with (d/"training.json").open("x") as f:
        json.dump(rec,f,allow_nan=False)
    print("complete",form,seed,rec["elapsed"],flush=True)


def main():
    q=argparse.ArgumentParser()
    q.add_argument("root",type=Path)
    q.add_argument("forms",nargs="+",choices=FORMS)
    q.add_argument("--seeds",nargs="+",type=int,default=[1,2,3])
    q.add_argument("--pilot",action="store_true")
    q.add_argument("--cpu",action="store_true")
    q.add_argument("--ordinary",action="store_true")
    q.add_argument("--resume",type=int,default=0,choices=(0,500,1200))
    a=q.parse_args()
    for seed in a.seeds:
        assert seed in (1,2,3)
        for form in a.forms:
            if a.cpu:
                fit(a.root,form,seed,"cpu",False,False,a.pilot,a.resume)
            else:
                assert os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
                check_temperature()
                torch.cuda.empty_cache()
                with torch.cuda.stream(torch.cuda.Stream()):
                    fit(a.root,form,seed,"cuda",not a.ordinary,True,a.pilot,a.resume)
                torch.cuda.synchronize()


if __name__=="__main__":
    main()
