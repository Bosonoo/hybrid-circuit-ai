"""WORLDSCHOOL. Local 52M education trial. One fixed 256-tick batch per update.

First run 'pre' through 110, saving update 100. In a separate process run 'fit'
from 100 and verify updates 101..110 exactly. Reinvoke 'fit' for resume.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import sys
import math
import time
import shutil
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_wire as w
import worldschool_balance as b
import quickstep as fast
from seafold_trial import proof,detach
from worldschool_clock import guard

TOTAL=1000
CHECKS=(100,300,TOTAL)
QUICK="70a57e040aaa08c3f5c63a3fe06eb2500e1b239e3b2ba16700093126fd55a711"
DECK="837595a3887fb8fbd9513da7116a6b5f21e57f965009adc46bec3a2426efddf9"


def safe(path,fn):
    assert not path.exists()
    tmp=path.with_suffix(path.suffix+".writing")
    with tmp.open("wb")as f:
        fn(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)
    return w.digest(path)


def note(path,v):
    import json
    h=safe(path,lambda f:f.write(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()))
    assert w.read(path)==v
    return h


def checks(home):
    receipt=home/"v2worldschool"/"quickstep.json"
    assert w.digest(receipt)==QUICK
    q=w.read(receipt)
    for k,v in q["programs"].items():assert v==w.digest(Path(__file__).with_name(k+".py"))
    a,c,d=q["steps"]
    assert a["last"]==d["last"]
    for j in range(3):
        for k in ("gradient","current","checkpoint"):
            assert a["ticks"][j][k]==c["ticks"][j][k]==d["ticks"][j][k]
    warm=lambda a:sum(x["seconds"]for x in a["ticks"][1:3])
    assert warm(a)>2*warm(c)
    assert shutil.disk_usage(home).free>17*2**30


def base(home,seed):
    checks(home)
    area=home/f"v2seafoldcourse{seed}"
    meta=w.prepare(area,"cuda")
    assert meta["seed"]==seed and meta["weights"]==w.PARENTS[seed-1]
    assert w.digest(home/f"v2seafoldapproved{seed}"/"accepted.f32")==meta["weights"]
    model=w.build(area,meta,"cuda",False).requires_grad_(False)
    part=w.select(model).requires_grad_(True)
    rest=w.flat(model,part)
    assert sum(p.numel()for p in part.parameters())==w.CHANGE
    return model,part,rest


def load(home,seed,arm):
    path=home/f"v2worldschool{seed}"
    assert arm in b.ARMS
    records=[w.read(path/n/"course.json")for n in b.ARMS]
    for k in ("active","labels","blocks","old","alphabet","materials"):
        assert len({w.stamp(r[k])for r in records})==1
    assert records[0]["first"]==records[1]["first"]!=records[2]["first"]
    target=path/arm
    course=records[b.ARMS.index(arm)]
    assert course["arm"]==arm and course["seed"]==seed
    for name,sha in course["data"].items():assert w.digest(target/name)==sha
    for k,v in course["materials"].items():
        assert v==w.digest(Path(__file__).with_name(k+".py"))
    import worldschool_cases as cases
    deck=cases.earlier()+cases.fresh()
    assert b.seal(deck)==DECK
    held={row["family"]for row in deck if row["key"]!="legacy"}
    assert len(held)==360
    for k,items in w.read(target/"labels.json").items():
        if k!="old":
            assert not held.intersection(r[1]for r in items)
    x,y=[torch.from_numpy(np.fromfile(target/(k+".i16"),dtype="<i2").reshape(TOTAL,12,256)).long()
         for k in ("x","y")]
    side=(x==2).cumsum(-1)*2-(x==3).cumsum(-1)
    assert torch.equal(y,x.roll(-1,-1).masked_fill(side!=1,-100))
    assert (x[:,:,0]==0).all() and (x[:,:,1]==1).all() and y.ne(-100).any(-1).all()
    assert int(y.ne(-100).sum())==course["labels"] and int(x.ne(0).sum())+12*TOTAL==course["active"]
    return target,course,x,y


def signature(seed,arm,course,rest):
    code={k:w.digest(Path(__file__).with_name(k+".py"))for k in
          ("worldschool_cases","worldschool_train","quickstep","worldschool_clock","seafold_trial")}
    return dict(seed=seed,arm=arm,course=w.stamp(course),code=code,model=w.stamp(w.code()),
                version=str(torch.__version__),parent=w.PARENTS[seed-1],rest=rest,checks=QUICK,
                exam=DECK,batch=12,span=256,total=TOTAL,mask="all replies and endings",
                rate=.0003,ramp=24,minimum=.1,clip=1.,optimizer="Adam",dtype="bf16",
                active=w.CHANGE,size=w.AMOUNT,keep=28197)


def update(net,part,opt,x,y,state,j):
    scale=min(1.,j/24)*(.1+.45*(1+math.cos(math.pi*max(0.,(j-24)/(TOTAL-24)))))
    opt.param_groups[0]["lr"]=.0003*scale
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out,tail=net(x,state)
    hit=y.ne(-100)
    cost=F.cross_entropy(out.float().flatten(0,1),y.flatten(),reduction="none",ignore_index=-100)
    risk=(cost.view_as(y).sum(1)/hit.sum(1)).mean()
    risk.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,foreach=False,error_if_nonfinite=True)
    assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
    if j in (1,100,101,110,300,1000):
        for layer in part.children():
            assert any(p.grad is not None and p.grad.abs().max().item()>0 for p in layer.parameters())
    opt.step()
    keep=detach(tail)
    row=dict(step=j,rate=opt.param_groups[0]["lr"],loss=risk.item(),norm=norm.item(),
             label=int(hit.sum()),active=int(x.ne(0).sum())+len(x))
    assert all(math.isfinite(v) for v in row.values())
    if j%50==0 or 100<=j<=110 or j==1:
        row["proof"]=proof(part,opt,keep)
    return row,keep


def capture(root,j,spec,part,opt,state,history,durations):
    cpu=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state()
    p=root/f"step{j}.pt"
    v=dict(at=j,group=spec,layer=part.state_dict(),optimizer=opt.state_dict(),state=state,
           history=history,durations=durations,cpu=cpu,gpu=gpu)
    h=safe(p,lambda f:torch.save(v,f))
    r=dict(at=j,file=h,params=w.flat(part),proof=proof(part,opt,state),
           history=w.stamp(history),spec=w.stamp(spec))
    assert history[-1]["proof"]==r["proof"]
    note(root/f"step{j}.json",r)


def restore(root,j,spec,part,opt):
    r=w.read(root/f"step{j}.json")
    p=root/f"step{j}.pt"
    assert r["spec"]==w.stamp(spec) and r["file"]==w.digest(p)
    v=torch.load(p,map_location="cpu",weights_only=True)
    assert v["group"]==spec and v["at"]==r["at"]==j
    part.load_state_dict(v["layer"],strict=True)
    assert w.flat(part)==r["params"]
    opt.load_state_dict(v["optimizer"])
    tail=tuple(tuple(x.cuda()for x in group)for group in v["state"])
    assert proof(part,opt,tail)==r["proof"]
    hist=v["history"]
    assert w.stamp(hist)==r["history"] and len(hist)==j
    torch.set_rng_state(v["cpu"])
    torch.cuda.set_rng_state(v["gpu"])
    return tail,hist,v["durations"]


def run(home,seed,arm,mode):
    assert mode in ("pre","fit") and seed in (1,2,3)
    start=time.monotonic()
    first=guard(home)
    net,part,rest=base(home,seed)
    target,course,x,y=load(home,seed,arm)
    group=signature(seed,arm,course,rest)
    net.train()
    fast.enable()
    stream=net.initial(12)
    assert sum(t.numel()for g in stream for t in g)==12*group["keep"]
    opt=torch.optim.Adam(part.parameters(),lr=.0003,foreach=False)
    final=110 if mode=="pre"else TOTAL
    result=target/(mode+".json")
    if result.is_file():
        receipt=w.read(result)
        assert receipt["spec"]==group and receipt["end"]==final
        print("already complete",seed,arm,mode,w.digest(result))
        return
    x,y=x.cuda(),y.cuda()
    history=[]
    durations=[]
    previous=None
    # An accepted restart point may be used at any later process invocation.
    for j in reversed(CHECKS):
        if j<=final and (target/f"step{j}.json").is_file():
            stream,history,durations=restore(target,j,group,part,opt)
            break
    if mode=="fit":
        previous=w.read(target/"pre.json")
        assert len(history)>=100 and previous["spec"]==group
        assert history[:min(110,len(history))]==previous["history"][:min(110,len(history))]
    offset=len(history)
    print("start",seed,arm,mode,offset,group["course"],flush=True)
    torch.cuda.reset_peak_memory_stats()
    checks=[first]
    for j in range(offset+1,final+1):
        if j%25==1:
            checks.append(guard(home))
        t=time.monotonic()
        row,stream=update(net,part,opt,x[j-1],y[j-1],stream,j)
        torch.cuda.synchronize()
        durations.append(time.monotonic()-t)
        if previous and j<=110:assert row==previous["history"][j-1]
        history.append(row)
        if j in CHECKS:capture(target,j,group,part,opt,stream,history,durations)
        if j==1 or j%50==0 or j==110:
            print("WORLDSCHOOL",seed,arm,j,round(row["loss"],4),checks[-1],
                  round(sum(durations[-50:]),3),flush=True)
    assert w.flat(net,part)==rest
    assert net.training and len(history)==len(durations)==final
    if mode=="fit":
        assert history[:110]==previous["history"]
        assert sum(r["active"]for r in history)==course["active"]
        assert sum(r["label"]for r in history)==course["labels"]
    value=dict(spec=group,history=history,end=final,offset=offset,last=w.flat(part),combined=w.flat(net),
               elapsed=time.monotonic()-start,temperatures=checks+[guard(home)],
               peak=torch.cuda.max_memory_allocated(),durations=durations,restored=10 if previous else 0)
    print("receipt",seed,arm,final,note(result,value),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
