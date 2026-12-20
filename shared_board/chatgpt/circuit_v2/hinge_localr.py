"""Local HINGE compatibility and speed with the same arithmetic in one CUDA launch."""
from pathlib import Path
from contextlib import nullcontext
import argparse
import json
import sys
import time
import math
import subprocess
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))

import hinge_kernel
import numpy as np
import torch
from hinge_train import (parent,inputs,setup,count,groups,piece,purpose,proof,signature,store,
                         digest,detached,arc,atomic,sources,STEPS,SCALE,GAP,BATCH,TICKS,ALPHABET)


def measurement():
    response=subprocess.run(["nvidia-smi","--query-gpu=temperature.gpu,memory.free,power.draw",
               "--format=csv,noheader,nounits"],timeout=10,check=True,stdout=subprocess.PIPE).stdout
    a,b,c=[float(v) for v in response.decode("ascii").strip().split(",")]
    return dict(celsius=a,free_mib=b,watts=c)


def train(a):
    setup(a.device,94517+a.seed)
    t0=time.monotonic()
    out=a.out
    stream,foils,data=inputs(a.data,a.seed,a.device)
    assert data["lines"][6:8]==["hinge0","hinge1"]
    on=a.device=="cuda"
    amp=lambda: torch.autocast("cuda",dtype=torch.bfloat16) if on else nullcontext()
    def clock():
        if on:
            torch.cuda.synchronize()
        return time.monotonic()-t0
    def record(label,**kw):
        item=dict(kind=label,step=step,since=clock(),**kw)
        with (out/"progress.jsonl").open("a",encoding="ascii") as f:
            f.write(json.dumps(item,allow_nan=False,sort_keys=True)+"\n")
        print(label,step,round(item["since"],3),flush=True)
    net=parent(a.family,a.seed,a.parent,a.origin,a.mode,False)
    net=net.to(a.device)
    step=0
    sample,_=piece(stream,1)
    check={}
    with torch.no_grad(),amp():
        v,s=net(sample)
        assert torch.isfinite(v).all()
        check["exact_parameters"]=True
        check.update(symbols=v.shape[0]*v.shape[1],state=sum(z.numel() for b in s for z in b)//BATCH)
        del v,s
    params=groups(net,a.family=="balladlarge")
    cfg=dict(view=a.view,penalty=SCALE,gap=GAP,foil=data["rival"],extra=data["first"],row=6,family=a.family,seed=a.seed,mode=a.mode,count=count(net),origin=a.origin,data=data["sha256"],
             code=sources(),device=a.device,amp=on,alphabet=ALPHABET,initial=check,steps=STEPS,
             batch=BATCH,length=TICKS,lr=[p["peak"] for p in params],clip=1.,warm=160,
             backend="native",kernel=digest(Path(hinge_kernel.__file__)),local=digest(Path(__file__)),algorithm="AdamW(.9,.95,.08)",torch=str(torch.__version__),
             condition=data["test"],package=digest(a.data/("v2hingedata"+str(a.seed))/"settings.json"))
    identity=signature(cfg)
    out.mkdir(parents=True,exist_ok=False)
    store(out/"settings.json",cfg)
    opt=torch.optim.AdamW(params,lr=0.,betas=(.9,.95),weight_decay=.08,fused=on)
    state=net.initial(BATCH)
    if a.restart:
        assert a.through==110
        old=json.loads((a.restart/"settings.json").read_bytes())
        assert old==cfg
        rec=json.loads((a.restart/"proof.json").read_bytes())
        save=a.restart/"u000100.pt"
        table=[json.loads(b) for b in (a.restart/"progress.jsonl").read_bytes().splitlines()]
        item,=[r for r in table if r["kind"]=="checkpoint" and r["step"]==100]
        assert digest(save)==item["sha256"]
        bank=torch.load(save,weights_only=True,map_location="cpu")
        assert bank["hash"]==identity and bank["step"]==100
        net.load_state_dict(bank["model"])
        opt.load_state_dict(bank["opt"])
        torch.set_rng_state(bank["cpu"])
        if on:
            torch.cuda.set_rng_state(bank["gpu"])
        state=tuple(tuple(x.to(a.device) for x in entry) for entry in bank["live"])
        step=100
        del bank
    record("start",config=identity)
    losses=[]
    acts=[]
    stats=[]
    current=step
    seconds=0.
    first=step
    start=clock()
    cutoff=time.monotonic()
    while step<a.through:
        if time.monotonic()>=cutoff or step in (100,109):
            readings=measurement()
            record("power",**readings)
            if readings["celsius"]>=82 or time.monotonic()-t0>720:
                raise RuntimeError("Local safety stop")
            cutoff=time.monotonic()+4.
        step+=1
        contact,targets=piece(stream,step)
        for group in opt.param_groups:
            group["lr"]=arc(step,STEPS,group["peak"],160)
        opt.zero_grad(set_to_none=True)
        with amp():
            logits,next_state=net(contact,state)
        marks=foils[step-1]
        loss,counts=purpose(logits,targets,a.view,marks)
        loss.backward()
        mag=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if a.mode!="bare" and step==2:
            grads={}
            for module in ("fan","probe","intensity","spread"):
                norm=float(getattr(net,module).weight.grad.norm())
                assert math.isfinite(norm) and norm>0.
                grads[module]=norm
            record("port",gradients=grads)
        opt.step()
        state=detached(next_state)
        if 100<step<=110:
            losses.append(loss.detach())
            acts.append(logits.detach().argmax(-1))
        stats.append(torch.cat((torch.stack((loss.detach(),mag)),counts)))
        if step%64==0 or step in (1,100,110,512,1280,a.through):
            t=clock()-start
            seconds+=t
            a1=torch.stack(stats).cpu().numpy()
            assert np.isfinite(a1).all() and len(a1)==step-current
            counters=a1[:,2:].astype("float64").sum(0).reshape(4,2)
            record("train",seconds=t,rate=BATCH*TICKS*len(a1)/t,n=len(a1),
                   loss=float(a1[:,0].mean()),grad=float(a1[:,1].mean()),max_grad=float(a1[:,1].max()),
                   lr=[group["lr"] for group in opt.param_groups],costs=counters.tolist())
            current=step
            stats.clear()
            if step==110:
                evidence=proof(net,opt,state,acts,losses)
                base=a.data/"v2hingelocal"/"first"/"proof.json"
                assert json.loads(base.read_bytes())==evidence
                if a.restart:
                    assert rec==evidence
                    record("restart",exact=True,n=evidence["n"],signature=signature(evidence))
                store(out/"proof.json",evidence)
                acts.clear()
                losses.clear()
            if step==100 or step%1024==0:
                save=out/f"u{step:06d}.pt"
                bank=dict(hash=identity,step=step,model=net.state_dict(),opt=opt.state_dict(),
                          live=state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if on else None)
                atomic(save,lambda path:torch.save(bank,path))
                record("checkpoint",sha256=digest(save))
                del bank
            start=clock()

    record("finished",from_step=first,through=step,seconds=seconds,rate=(step-first)*BATCH*TICKS/seconds,
           peak=torch.cuda.max_memory_allocated(),sha256=None)


def run(root,repeated):
    folder=root/"v2spindlefitbareballadlarge1"
    output=root/"v2hingelocalr"
    receipt=json.loads((output/"gradients.json").read_bytes())
    assert receipt["code"]==digest(Path(hinge_kernel.__file__)) and len(receipt["rows"])==12
    assert all(z[k]==0. for z in receipt["rows"] for k in ("forward","decay","stimulus","initial"))
    hinge_kernel.enable()
    row=json.loads((folder/"progress.jsonl").read_bytes().splitlines()[-1])
    assert row["kind"]=="finished" and row["through"]==10240
    before=measurement()
    if before["celsius"]>=78 or before["free_mib"]<6850:
        raise RuntimeError("Keep the GPU clear for the user")
    train(argparse.Namespace(device="cuda",seed=1,through=110,view="plain",
         data=root,mode="bare",family="balladlarge",origin=row["sha256"],
         parent=folder/"parameters.f32",out=output/("replay" if repeated else "first"),
         restart=output/"first" if repeated else None))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--replay",action="store_true")
    a=cli.parse_args()
    run(a.root,a.replay)
