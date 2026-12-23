"""INCHARACTER. Fit the writer on decisions with consequences, replay at sixty."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("RAYON_NUM_THREADS","1")
from pathlib import Path
import sys
import time
import math
import json
import shutil
import hashlib
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_lesson as course
import incharacter_cases as world
import scriptorium_play as old
import hinge_kernel
from hinge_home import Monitor
from book_train import arc,proof,setup,atomic,store,digest,detached,trace_tensor
from scriptorium_fit import checksum,PARENTS,read
from incharacter_lesson import STEPS,TICKS,BATCH
from incharacter_cases import SEED,signature

LOCK="f656f05762945d34afce7030092585d07e071d1b70c92bed6beb644b432b61be"
CASES="3d17a1a630217141e4447c072e88e2861ec203d89fa376be3938819928208d10"
COUNTS={"onceballadlarge":4524288,"barebriefbase":886272,"bareequalres":883200}
COURSES=world.ARMS[1:]
PHASES=("pre","fit")
START,END,WARM=60,70,24
RATE=.0003
FILES=tuple(sorted(set(("incharacter_cases","incharacter_lesson","incharacter_fit",
    "incharacter_grade","crossorder_lesson","crossorder_cases","autograph_course","scriptorium_play","book_rivet","book_glint",
    "book_pledge","book_affix","hinge_kernel","hinge_home",*old.training.FILES))))


def folder(h,a,i,v):
    return h/("v2incharacter"+v+a+str(i))


def method(a,i,v,src,meta):
    assert course.frozen()==LOCK and world.lock()==CASES
    assert a in PARENTS and i in (1,2,3) and v in COURSES
    return dict(actor=a,seed=i,course=v,base="open",parent=src,lock=LOCK,questions=CASES,
        code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
        data=meta,changed=COUNTS[a],
        train="goal,trace,last",extra=0,version=str(torch.__version__),clip=1.,rate=RATE,warm=WARM,
        decay=.01,betas=[.9,.95],schedule="arc",dtype="bf16",optimizer="AdamW_fused",
        steps=STEPS,reset="independent",start=START,verify=END,ticks=TICKS,batch=BATCH,salt=SEED+i)


def selected(net):
    last=net.base.layers[-1] if hasattr(net.base,"layers") else net.base.blocks[-1]
    return torch.nn.ModuleDict(dict(goal=net.goal,trace=net.trace,tail=last))


def immutable(net):
    ids=set(map(id,selected(net).parameters()))
    h=hashlib.sha256()
    for k,p in net.named_parameters():
        if id(p) not in ids:
            assert not p.requires_grad
            h.update(k.encode("ascii"))
            trace_tensor(h,p)
    return h.hexdigest()


def loss(logits,y):
    n,t=y.shape
    hit=y.ne(-100)
    per=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction="none",ignore_index=-100)
    avg=per.reshape(n,t).sum(1)/hit.sum(1).clamp_min(1)
    pred=logits.detach().argmax(-1)
    ok=(pred.eq(y)|~hit).all(1)
    return avg.mean(),avg.detach(),ok,pred.detach().masked_fill(~hit,0)


def reading(path,get=read):
    record=get(path/"result.json")
    assert record["file"]==digest(path/"contact.pt")
    assert record["trace"]==digest(path/"steps.json")
    assert record["proof"]==signature(get(path/"proof.json"))
    return record


def saved(p,v,setup_hash,goal,opt=None):
    doc=reading(p/v)
    assert doc["settings"]==setup_hash and doc["phase"]==v
    blob=torch.load(p/v/"contact.pt",weights_only=True,map_location="cpu")
    assert blob["setup"]==setup_hash and blob["step"]==doc["saved"]
    goal.load_state_dict(blob["goal"])
    assert checksum(goal)==doc["trained"]
    if opt is not None:
        opt.load_state_dict(blob["optimizer"])
        torch.set_rng_state(blob["cpu"])
        torch.cuda.set_rng_state(blob["gpu"])
    return blob


def train(p,stage,phase,cfg,network,data,watch):
    seal=digest(p/"settings.json")
    setup("cuda",cfg["salt"])
    stream=torch.from_numpy(data[0][COURSES.index(cfg["course"])]).to("cuda").long()
    target=torch.from_numpy(data[1]).to("cuda").long()
    groups=torch.from_numpy(data[2]).to("cuda")
    net=network.to("cuda").train().requires_grad_(False)
    before=immutable(net)
    assert checksum(net)==cfg["parent"]["sha256"]
    goal=selected(net)
    active=set(map(id,goal.parameters()))
    start_hash=checksum(goal)
    goal.requires_grad_(True)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==cfg["changed"]
    opt=torch.optim.AdamW(goal.parameters(),lr=0.,weight_decay=cfg["decay"],betas=tuple(cfg["betas"]),fused=True)
    pre=phase=="pre"
    first,last=(1,END) if pre else (START+1,STEPS)
    if pre:
        state=net.initial(BATCH)
    else:
        restore=saved(p,"pre",seal,goal,opt)
        state=tuple(tuple(t.cuda() for t in layer) for layer in restore["state"])
        assert restore["step"]==START and restore["frozen"]==before
        del restore
    assert stream[:, :, 0].eq(0).all() and stream[:, :, 1].eq(1).all()
    records=[]
    actions=[]
    losses=[]
    gradients=[]
    out=stage/"work"
    out.mkdir()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    now=time.monotonic()
    for step in range(first,last+1):
        watch(step)
        opt.param_groups[0]["lr"]=arc(step,STEPS,RATE,WARM)
        opt.zero_grad(set_to_none=True)
        x,y=stream[step-1],target[step-1]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            outputs,tail=net(x,state)
        risk,per,ok,pred=loss(outputs,y)
        risk.backward()
        norm=torch.nn.utils.clip_grad_norm_(goal.parameters(),cfg["clip"],error_if_nonfinite=True)
        if step in (1,START,START+1,END,STEPS):
            g={k:float(v.grad.norm()) for k,v in goal.named_parameters() if v.grad is not None}
            assert all(sum(x for k,x in g.items() if k.startswith(t+"."))>0 for t in ("goal","trace","tail"))
            assert all(q.grad is None for k,q in net.named_parameters() if id(q) not in active)
            gradients.append(dict(step=step,all_grad=g))
        opt.step()
        state=detached(tail)
        which=F.one_hot(groups[step-1].long(),len(world.TYPES)).float()
        counts=which.sum(0)
        details=torch.cat([torch.stack((risk.detach(),norm)),
                    (per[:,None]*which).sum(0)/counts.clamp_min(1),(ok[:,None]*which).sum(0),counts])
        records.append(details)
        if START<step<=END:
            actions.append(pred)
            losses.append(risk.detach())
        if step in (START,STEPS):
            stamp=checksum(goal)
            assert stamp!=start_hash and (step==START)==pre
            saved_state=dict(goal=goal.state_dict(),optimizer=opt.state_dict(),step=step,setup=seal,state=state,
                frozen=before,gpu=torch.cuda.get_rng_state(),cpu=torch.get_rng_state())
            atomic(out/"contact.pt",lambda q:torch.save(saved_state,q))
        if step==END:
            # The inherited proof function normally verifies the interval 100..110.
            check=proof(goal,opt,state,actions,losses)
            check["target_step"]=END
            assert len(check["losses"])==END-START and check["n"]==(END-START)*TICKS*BATCH
            if not pre:
                assert check==read(p/"pre"/"proof.json")
            store(out/"proof.json",check)
        if step%20==0 or step in (1,END,STEPS):
            assert torch.isfinite(torch.stack(records)).all()
            print(step,round(float(risk.detach()),5),flush=True)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-now
    assert before==immutable(net)
    raw=torch.stack(records).cpu().tolist()
    assert len(raw)==last-first+1 and all(math.isfinite(x) for row in raw for x in row)
    stats=[dict(step=j,rate=arc(j,STEPS,RATE,WARM),loss=r[0],norm=r[1],
                losses=list(r[2:10]),exact=list(map(int,r[10:18])),sizes=list(map(int,r[18:26])))
                for j,r in enumerate(raw,first)]
    store(out/"steps.json",dict(rows=stats,flows=gradients))
    result=dict(settings=seal,phase=phase,file=digest(out/"contact.pt"),initial=start_hash,trained=stamp,
           saved=START if pre else STEPS,first=first,last=last,updates=len(raw),checks=watch.n,seconds=elapsed,
           cooling=watch.seconds,peak=int(torch.cuda.max_memory_allocated()),trace=digest(out/"steps.json"),
           start_loss=raw[0][0],end_loss=raw[-1][0],frozen=before,proof=signature(check))
    store(out/"result.json",result)
    assert reading(out)==result
    return out,result


def run(h,a,i,v,phase,attempt):
    assert sys.flags.isolated and not sys.flags.optimize and torch.cuda.is_available()
    assert phase in PHASES and attempt>0 and v in COURSES and a in PARENTS and 1<=i<=3
    p=folder(h,a,i,v)
    if (p/phase).exists() or (phase=="fit" and not (p/"pre"/"result.json").exists()):
        raise FileExistsError("phase not available")
    if shutil.disk_usage(h).free//2**20<14500:
        raise RuntimeError("disk reserve")
    stage=p/(phase+str(attempt))
    stage.mkdir(exist_ok=False,parents=True)
    watch=Monitor(stage,phase)
    store(stage/"begin.json",dict(phase=phase,attempt=attempt,actor=a,seed=i,course=v,
                                  held=CASES,plan=LOCK,code=digest(Path(__file__))))
    try:
        watch(0,True)
        batch=course.generate(h,i)
        reader,_,source=old.inherited(h,a,i,"open")
        cfg=method(a,i,v,source,batch[-1])
        if (p/"settings.json").exists():
            assert read(p/"settings.json")==cfg
        else:
            store(p/"settings.json",cfg)
        hinge_kernel.enable()
        out,result=train(p,stage,phase,cfg,reader.net,batch,watch)
        watch(result["last"],True)
        out.rename(p/phase)
        store(stage/"finished.json",dict(source=digest(p/phase/"result.json"),
              seconds=time.monotonic()-watch.start,cooling=watch.seconds,samples=digest(stage/"samples.jsonl")))
        print(a,i,v,phase,result["file"],flush=True)
    except BaseException as exc:
        store(stage/"stop.json",dict(kind=type(exc).__name__,step=watch.step,
                                          elapsed=time.monotonic()-watch.start,checks=watch.n))
        raise


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5],int(sys.argv[6]))
