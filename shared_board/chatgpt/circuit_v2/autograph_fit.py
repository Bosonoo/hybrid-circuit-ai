"""AUTOGRAPH. Two matched fine-tunes of the verified LONGVIEW Fade circuit."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
from pathlib import Path
import sys
import json
import math
import time
import shutil
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import autograph_course as deck
from autograph_cases import STEPS,PARENTS,COURSES,SEED,lock
from book_train import arc,proof,signature,store,atomic,detached,setup,count,digest
from longview_train import Longview,checksum,piece,purpose,BATCH,TICKS
import longview_load as old
from hinge_home import Monitor
import hinge_kernel

WARM=80
MAXN=STEPS*TICKS+1
FILES=("autograph_fit","autograph_course","autograph_cases","selfname_cases",
       "longview_load","longview_audit","hinge_home","hinge_local","hinge_kernel")


def read(path):
    return json.loads(path.read_bytes())


def code():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in FILES}


def folder(h,a,i,k,phase="fit"):
    return h/("v2autograph"+phase+k+a+str(i))


def source(h,a,i):
    cfg,end,p,seal=old.last(h,a,i,"fade")
    return dict(parent=end["sha256"],checkpoint=seal,configuration=signature(cfg),
        inherited=cfg["count"],alphabet=cfg["alphabet"]),p


def data(h,i,k):
    folder=deck.folder(h,i)
    rec=read(folder/"settings.json")
    f=folder/(k+".u16")
    assert rec["lock"]==lock()==deck.SEAL and rec["course"]==deck.freeze()
    assert rec["seed"]==i and rec["steps"]==STEPS and rec["overlap"]==0
    assert rec["alphabet"]==deck.ALPHABET and rec["replaced"]==list(deck.ROWS)
    assert all(code()[s]==v for s,v in rec["code"].items() if s in code())
    assert rec["schedule"][k]["stream"]==digest(f)
    m=np.fromfile(f,dtype="<u2").reshape(BATCH,MAXN)
    assert rec["schedule"][k]["row_hashes"]==[deck.digest(row) for row in m]
    assert not m[:,0].any() and not np.any((m&deck.CODE)==7)
    return m,dict(dataset=digest(folder/"settings.json"),stream=digest(f),
                  lessons=rec["worlds"],targets=rec["schedule"][k]["all_assistant"])


def method(h,a,i,k,src,course):
    assert a in PARENTS and i in (1,2,3) and k in COURSES
    lr=[.00005,.00015] if a=="onceballadlarge" else [.00012,.0002]
    return dict(arm=a,seed=i,version=k,code=code(),lr=lr,warm=WARM,steps=STEPS,
       batch=BATCH,ticks=TICKS,betas=[.9,.95],decay=.08,clip=1.,backend="cuda_serial_bf16",
       framework=str(torch.__version__),salt=SEED,held=lock(),**src,**course)


def network(a,fast):
    size,kind=old.FAMILIES[a[4:]]
    base=old.make(kind,size,fast) if a.startswith("bare") else old.Refrain(size,fast,1)
    return Longview(base,"fade",fast)


def original(a,path,cfg):
    assert digest(path)==cfg["checkpoint"] and cfg["alphabet"]==deck.ALPHABET
    net=network(a,True)
    bank=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    assert bank["hash"]==cfg["configuration"] and bank["step"]==old.STEPS
    net.load_state_dict(bank["model"])
    assert count(net)==cfg["inherited"] and checksum(net)==cfg["parent"]
    return net


def retrieve(p,cfg,step):
    rows=old.lines(p/"steps.jsonl")
    r,=[d for d in rows if d["kind"]=="checkpoint" and d["step"]==step]
    f=p/("u%06d.pt"%step)
    assert cfg==read(p/"settings.json") and r["sha256"]==digest(f)
    checkpoint=torch.load(f,weights_only=True,map_location="cpu",mmap=True)
    assert checkpoint["hash"]==signature(cfg) and checkpoint["step"]==step
    assert r["flat"]==checkpoint["weights"]
    return checkpoint


def practice(h,a,i,k,phase,monitor,out):
    setup("cuda",SEED+i)
    src,path=source(h,a,i)
    samples,course=data(h,i,k)
    cfg=method(h,a,i,k,src,course)
    store(out/"settings.json",cfg)
    stream=torch.from_numpy(samples.astype(np.int32)).to("cuda")
    del samples
    net=original(a,path,cfg).to("cuda")
    groups=[dict(params=list(m.parameters()),peak=lr)
            for m,lr in zip((net.base,net.goal),cfg["lr"],strict=True)]
    opt=torch.optim.AdamW(groups,lr=0.,betas=tuple(cfg["betas"]),weight_decay=cfg["decay"],fused=True)
    state=net.initial(BATCH)
    step=0
    pre=phase=="pre"
    through=110 if pre else STEPS
    prior=folder(h,a,i,k,"pre")
    if not pre:
        check=read(prior/"proof.json")
        bank=retrieve(prior,cfg,100)
        net.load_state_dict(bank["model"])
        assert checksum(net)==bank["weights"]
        opt.load_state_dict(bank["opt"])
        state=tuple(tuple(z.to("cuda") for z in layer) for layer in bank["live"])
        torch.set_rng_state(bank["cpu"])
        torch.cuda.set_rng_state(bank["gpu"])
        step=100
        del bank
    def clock():
        torch.cuda.synchronize()
        return time.monotonic()
    def record(label,**kw):
        v=dict(kind=label,step=step,**kw)
        with (out/"steps.jsonl").open("a",encoding="ascii") as f:
            f.write(json.dumps(v,allow_nan=False,sort_keys=True)+"\n")
        if label!="train" or step in (1,100,110,256,512,768,STEPS):
            print(label,step,v.get("rate",""),flush=True)
    entry=step
    record("start",model=checksum(net),configuration=signature(cfg),
           initial_scalars=sum(t.numel() for b in state for t in b)//BATCH)
    stats=[]
    losses=[]
    decisions=[]
    seconds=0.
    chunk=step
    started=clock()
    while step<through:
        if step:
            monitor(step)
        step+=1
        x,y=piece(stream,step)
        for g in opt.param_groups:
            g["lr"]=arc(step,STEPS,g["peak"],WARM)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits,tail=net(x,state)
        loss,counts=purpose(logits,y)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"])
        if step in (1,100,110,STEPS):
            gradients=[sum(float(p.grad.norm()) for p in g["params"] if p.grad is not None)
                        for g in opt.param_groups]
            assert all(math.isfinite(v) and v>0. for v in gradients)
            record("flow",gradients=gradients)
        opt.step()
        state=detached(tail)
        if 100<step<=110:
            decisions.append(logits.detach().argmax(-1))
            losses.append(loss.detach())
        stats.append(torch.cat((torch.stack((loss.detach(),norm)),counts)))
        if step%64==0 or step in (1,100,110,through):
            period=clock()-started
            seconds+=period
            table=torch.stack(stats).cpu().numpy()
            assert len(table)==step-chunk and np.isfinite(table).all()
            record("train",n=len(table),rate=len(table)*TICKS*BATCH/period,seconds=period,
                 loss=float(table[:,0].mean()),grad=float(table[:,1].mean()),max_grad=float(table[:,1].max()),
                 costs=table[:,2:].astype("float64").sum(0).reshape(4,2).tolist(),
                 lr=[p["lr"] for p in opt.param_groups])
            stats.clear()
            chunk=step
            if step==110:
                q=proof(net,opt,state,decisions,losses)
                if not pre:
                    assert q==check
                    record("resume",receipt=signature(q),matched=q["n"])
                store(out/"proof.json",q)
                losses.clear()
                decisions.clear()
            if step in (100,STEPS):
                flat=checksum(net)
                target=out/("u%06d.pt"%step)
                obj=dict(hash=signature(cfg),step=step,model=net.state_dict(),opt=opt.state_dict(),
                    live=state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),weights=flat)
                atomic(target,lambda p:torch.save(obj,p))
                record("checkpoint",sha256=digest(target),flat=flat)
                del obj
            started=clock()
    record("finished",rate=(step-entry)*TICKS*BATCH/seconds,peak=torch.cuda.max_memory_allocated(),
        seconds=seconds,weights=checksum(net),through=through,entry=entry)
    return cfg


def verify(cfg,rows,receipt,pre):
    step=0 if pre else 100
    through=110 if pre else STEPS
    assert cfg["steps"]==STEPS and receipt["target_step"]==110
    assert receipt["n"]==BATCH*TICKS*10
    assert rows[0]["configuration"]==signature(cfg) and rows[0]["step"]==step
    if pre:
        assert rows[0]["model"]==cfg["parent"]
    for r in rows:
        if r["kind"]=="train":
            assert r["n"]>0 and step+r["n"]==r["step"] and r["seconds"]>0
            assert all(math.isfinite(r[q]) for q in ("loss","max_grad","grad","rate"))
            assert r["lr"]==[arc(r["step"],STEPS,v,WARM) for v in cfg["lr"]]
            step=r["step"]
    assert step==through
    proof=[r for r in rows if r["kind"]=="resume"]
    assert proof==([] if pre else [dict(kind="resume",step=110,matched=receipt["n"],
                                       receipt=signature(receipt))])
    end=rows[-1]
    assert end["kind"]=="finished" and end["through"]==through and end["entry"]==(0 if pre else 100)
    ck,=[r for r in rows if r["kind"]=="checkpoint"]
    assert ck["step"]==(100 if pre else STEPS)
    if not pre:
        assert end["weights"]==ck["flat"]
    return ck


def run(h,a,i,k,phase,attempt=1):
    assert sys.flags.isolated and not sys.flags.optimize and torch.cuda.is_available()
    pre=phase=="pre"
    target=folder(h,a,i,k,phase)
    if target.exists() or (not pre and not (folder(h,a,i,k,"pre")/"approved.json").is_file()):
        raise FileExistsError("phase not available")
    if shutil.disk_usage(h).free//2**20<12288+(640 if a==PARENTS[0] else 90):
        raise RuntimeError("Disk reserve")
    slot=folder(h,a,i,k,"home")/(phase+str(attempt))
    slot.mkdir(exist_ok=False,parents=True)
    out=slot/"work"
    out.mkdir()
    control=Monitor(slot,phase)
    store(slot/"settings.json",dict(arm=a,seed=i,version=k,phase=phase,attempt=attempt,
           code=code(),held=lock(),course=deck.freeze()))
    try:
        control(0,True)
        hinge_kernel.enable()
        cfg=practice(h,a,i,k,phase,control,out)
        end=110 if pre else STEPS
        control(end,True)
        assert read(out/"settings.json")==cfg
        rows=old.lines(out/"steps.jsonl")
        q=read(out/"proof.json")
        proof=verify(cfg,rows,q,pre)
        assert proof["sha256"]==digest(out/("u%06d.pt"%proof["step"]))
        if not pre:
            assert q==read(folder(h,a,i,k,"pre")/"proof.json")
        record=dict(phase=phase,attempt=attempt,step=end,samples=digest(slot/"samples.jsonl"),
                    checks=control.n,cooling=control.seconds,wall=time.monotonic()-control.start,
                    settings=signature(cfg),steps=digest(out/"steps.jsonl"),proof=signature(q),
                    checkpoint=proof["sha256"],flat=proof["flat"])
        store(out/"approved.json",record)
        if target.exists():
            raise FileExistsError("another finished phase")
        out.rename(target)
        store(slot/"verified.json",record)
        print(a,i,k,phase,"verified",round(record["wall"]),round(record["cooling"]),flush=True)
    except BaseException as exc:
        store(slot/"stopped.json",dict(kind=type(exc).__name__,seconds=time.monotonic()-control.start,
                             checks=control.n,step=control.step))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=COURSES)
    cli.add_argument("phase",choices=("pre","fit"))
    cli.add_argument("--attempt",type=int,default=1)
    run(**vars(cli.parse_args()))
