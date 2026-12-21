"""AUTHORSHIP. Retain immutable references to the frozen body. Update the two traces only."""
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
import portage_fit as parent
from authorship_cell import Authorship
import authorship_data as deck
from authorship_cases import STEPS,PARENTS,COURSES,SEED,lock,ROWS
from book_train import arc,proof,signature,store,atomic,detached,setup,count,digest
from longview_train import Longview,checksum,piece,purpose,BATCH,TICKS
import longview_load as old
from hinge_home import Monitor
import hinge_kernel

WARM=80
MAXN=STEPS*TICKS+1
FILES=("authorship_cell","authorship_fit","authorship_data","authorship_cases","giftbox_cases",
       "book_duet","longview_cell","book_scan","book_cell","refrain_cell","portage_fit","portage_data","portage_cases","violin_cases","autograph_fit","autograph_course",
       "autograph_cases","selfname_cases","longview_train","book_train","hinge_train",
       "longview_load","longview_audit","hinge_home","hinge_local","hinge_kernel")


def read(path):
    return json.loads(path.read_bytes())


def code():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in FILES}


def folder(h,a,i,k,phase="fit"):
    return h/("v2authorship"+phase+k+a+str(i))


SEAL="19fd188d08f127276d4baf8ec4e540cd235a7003e5e5b47b5252d1b44749c2ec"
FACTOR={"owner":0.,"writer":0.}


def source(h,a,i):
    prior,_=parent.source(h,a,i)
    _,_,course=parent.data(h,i,"ordinary")
    cfg=parent.method(h,a,i,"ordinary",prior,course)
    p=parent.folder(h,a,i,"ordinary")
    approved=read(p/"approved.json")
    assert cfg==read(p/"settings.json") and signature(cfg)==approved["settings"]
    assert approved["steps"]==digest(p/"steps.jsonl")
    stage=read(p/"proof.json")
    assert signature(stage)==approved["proof"]
    assert stage==read(parent.folder(h,a,i,"ordinary","pre")/"proof.json")
    ck=parent.verify(cfg,old.lines(p/"steps.jsonl"),stage,False)
    assert ck["flat"]==approved["flat"] and ck["sha256"]==approved["checkpoint"]
    return dict(parent=ck["flat"],checkpoint=ck["sha256"],configuration=signature(cfg),
             lineage=cfg["parent"],inherited=cfg["inherited"],alphabet=cfg["alphabet"]),p/("u%06d.pt"%parent.STEPS)


def data(h,i,k):
    p=deck.folder(h,i)
    doc=read(p/"settings.json")
    assert doc["lock"]==lock()==SEAL and doc["code"]==deck.code()
    assert doc["seed"]==i and doc["steps"]==STEPS and doc["overlap"]==0
    assert doc["alphabet"]==deck.ALPHABET and doc["rows"]==list(ROWS)
    assert doc["episodes"]==len(ROWS)*STEPS and doc["prior"]==deck.previous_course(h,i)[1]
    x=np.fromfile(p/"stream.u16",dtype="<u2").reshape(BATCH,MAXN)
    clash=np.fromfile(p/"against.u16",dtype="<u2").reshape(STEPS,len(ROWS),3)
    assert doc["stream"]==deck.digest(x) and doc["contrasts"]==deck.digest(clash)
    assert doc["row_hashes"]==[deck.digest(row) for row in x]
    assert not x[:,0].any() and not np.any((x&deck.CODE)==7)
    assert not x[ROWS,::TICKS].any()
    positions=clash[:,:,0].astype(np.int64)+np.arange(STEPS)[:,None]*TICKS+1
    ref=x[np.array(ROWS)[None,:],positions]
    assert np.array_equal(ref&deck.CODE,clash[:,:,1]) and (ref&deck.ANSWER).all()
    assert np.array_equal(clash[:,:,1],clash[:,np.arange(len(ROWS))^1,2])
    assert np.all(clash[:,:,1]!=clash[:,:,2])
    return x,clash,dict(dataset=digest(p/"settings.json"),stream=doc["stream"],contrasts=doc["contrasts"],
                    lessons=doc["teacher"],alpha=FACTOR[k],margin=1.,positions=len(ROWS))


def paired(logits,where,ref):
    # Teacher contact is downstream of the model. Only the first different
    # truth after an identical prefix contributes to this term.
    tick,wanted,rival=ref.unbind(1)
    n=logits.shape[-1]
    base=(where*logits.shape[1]+tick)*n
    pick=torch.stack((base+wanted,base+rival)).flatten()
    a,b=logits.reshape(-1).index_select(0,pick).float().chunk(2,0)
    return torch.nn.functional.softplus(1.+b-a).mean()


def method(h,a,i,k,src,course):
    assert a in PARENTS and i in (1,2,3) and k in COURSES
    lr=[.00025,.0015]
    new=256*(640 if a=="onceballadlarge" else 256)+49664
    return dict(arm=a,seed=i,version=k,code=code(),lr=lr,warm=WARM,steps=STEPS,
       batch=BATCH,ticks=TICKS,betas=[.9,.95],decay=.08,clip=1.,backend="cuda_serial_bf16",
       added=new,trainable=2*new,total=src["inherited"]+new,state_added=257,
       framework=str(torch.__version__),salt=SEED,held=lock(),**src,**course)


def original(a,path,cfg,fast=True):
    assert digest(path)==cfg["checkpoint"] and cfg["alphabet"]==deck.ALPHABET
    net=parent.network(a,fast)
    bank=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    assert bank["hash"]==cfg["configuration"] and bank["step"]==parent.STEPS
    net.load_state_dict(bank["model"])
    assert count(net)==cfg["inherited"] and checksum(net)==cfg["parent"]
    return net


def wrap(base,cfg,fast):
    net=Authorship(base,cfg["version"],fast)
    assert count(net)==cfg["trainable"] and count(net.trace)==cfg["added"]
    assert sum(p.numel() for p in net.parameters())==cfg["total"]
    assert sum(t.numel() for t in net.trace.initial(1))==cfg["state_added"]
    return net


def agree(net,base,stream):
    # Same weights and inputs, including old activity and readout. The trace
    # may acquire voltages but its coupling is initially exactly zero.
    x,_=piece(stream,1)
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        old,a=base(x)
        y,b=net(x)
        assert torch.equal(old,y) and torch.isfinite(y).all()
        assert len(a)+1==len(b)
        assert all(torch.equal(p,q) for s,t in zip(a,b[:-1],strict=True)
                   for p,q in zip(s,t,strict=True))
        assert b[-1][0].count_nonzero().item()>0
    return x.numel()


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
    samples,ref,course=data(h,i,k)
    cfg=method(h,a,i,k,src,course)
    store(out/"settings.json",cfg)
    stream=torch.from_numpy(samples.astype(np.int32)).to("cuda")
    del samples
    pairs=torch.from_numpy(ref.astype(np.int64)).to("cuda")
    positions=torch.tensor(ROWS,device="cuda")
    base=original(a,path,cfg)
    net=wrap(base,cfg,True).to("cuda")
    base.to("cuda")
    matched=agree(net,base,stream)
    fixed=checksum(net.base)
    initial=checksum(base)
    assert initial==cfg["parent"] and matched==BATCH*TICKS
    del base
    groups=[dict(params=list(m.parameters()),peak=lr)
            for m,lr in zip((net.goal,net.trace),cfg["lr"],strict=True)]
    opt=torch.optim.AdamW(groups,lr=0.,betas=tuple(cfg["betas"]),weight_decay=cfg["decay"],fused=True)
    state=net.initial(BATCH)
    step=0
    pre=phase=="pre"
    through=110 if pre else STEPS
    prior=folder(h,a,i,k,"pre")
    if not pre:
        check=read(prior/"proof.json")
        bank=retrieve(prior,cfg,100)
        net.load_delta(bank["model"])
        assert checksum(net)==bank["weights"] and fixed==bank["frozen"]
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
    record("start",model=checksum(net),configuration=signature(cfg),parity=matched,
           inherited=initial,frozen=fixed,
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
        normal,counts=purpose(logits,y)
        extra=paired(logits,positions,pairs[step-1])
        loss=normal+cfg["alpha"]*extra
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"])
        if step in (1,2,100,110,STEPS):
            gradients=[sum(float(p.grad.norm()) for p in g["params"] if p.grad is not None)
                        for g in opt.param_groups]
            assert all(math.isfinite(v) and v>0. for v in gradients)
            first=float(net.trace.contacts.weight.grad.norm())
            last=float(net.trace.send.weight.grad.norm())
            assert (first==0. if step==1 else first>0.) and last>0.
            assert all(p.grad is None for p in net.base.parameters())
            record("flow",gradients=gradients,inward=first,outward=last)
        opt.step()
        state=detached(tail)
        if 100<step<=110:
            decisions.append(logits.detach().argmax(-1))
            losses.append(loss.detach())
        stats.append(torch.cat((torch.stack((loss.detach(),norm,normal.detach(),extra.detach())),counts)))
        if step%64==0 or step in (1,100,110,through):
            period=clock()-started
            seconds+=period
            table=torch.stack(stats).cpu().numpy()
            assert len(table)==step-chunk and np.isfinite(table).all()
            record("train",n=len(table),rate=len(table)*TICKS*BATCH/period,seconds=period,
                 loss=float(table[:,0].mean()),grad=float(table[:,1].mean()),max_grad=float(table[:,1].max()),
                 ordinary=float(table[:,2].mean()),comparison=float(table[:,3].mean()),
                 costs=table[:,4:].astype("float64").sum(0).reshape(4,2).tolist(),
                 lr=[p["lr"] for p in opt.param_groups])
            stats.clear()
            chunk=step
            if step==110:
                q=proof(torch.nn.ModuleList((net.goal,net.trace)),opt,state,decisions,losses)
                q.update(frozen=checksum(net.base))
                assert q["frozen"]==fixed
                if not pre:
                    assert q==check
                    record("resume",receipt=signature(q),matched=q["n"])
                store(out/"proof.json",q)
                losses.clear()
                decisions.clear()
            if step in (100,STEPS):
                flat=checksum(net)
                target=out/("u%06d.pt"%step)
                assert checksum(net.base)==fixed
                obj=dict(hash=signature(cfg),step=step,model=net.delta(),frozen=fixed,opt=opt.state_dict(),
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
    assert rows[0]["inherited"]==cfg["parent"] and rows[0]["parity"]==BATCH*TICKS
    assert rows[0]["frozen"]==receipt["frozen"]
    flow=[r for r in rows if r["kind"]=="flow"]
    assert [r["step"] for r in flow]==([1,2,100,110] if pre else [110,STEPS])
    assert all(r["outward"]>0 and (r["inward"]==0 if r["step"]==1 else r["inward"]>0) for r in flow)
    for r in rows:
        if r["kind"]=="train":
            assert r["n"]>0 and step+r["n"]==r["step"] and r["seconds"]>0
            assert all(math.isfinite(r[q]) for q in ("loss","max_grad","grad","rate"))
            assert math.isclose(r["loss"],r["ordinary"]+cfg["alpha"]*r["comparison"],abs_tol=1.e-5)
            assert r["comparison"]>=0.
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
    if shutil.disk_usage(h).free//2**20<12288+90:
        raise RuntimeError("Disk reserve")
    slot=folder(h,a,i,k,"home")/(phase+str(attempt))
    slot.mkdir(exist_ok=False,parents=True)
    out=slot/"work"
    out.mkdir()
    control=Monitor(slot,phase)
    store(slot/"settings.json",dict(arm=a,seed=i,version=k,phase=phase,attempt=attempt,
           code=code(),held=lock(),course=SEAL))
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
