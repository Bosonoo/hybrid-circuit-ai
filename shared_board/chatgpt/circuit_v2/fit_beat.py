"""A local timing control with matched inputs, parameters and training budget."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from beat_cell import ARMS,Beat,WIDTH
import beat_world as w
import checkpoint as ck
from trainer import now
from visit_full import write,read,fp


LR=.003
MID=w.STEPS//2


def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def params(net):
    return hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in net.parameters())).hexdigest()


def setup(cfg):
    if cfg.get("impulse",False):
        from pulse_beat import Pulse
        net=Pulse(cfg["arm"],cfg["seed"])
    else:
        net=Beat(cfg["arm"],cfg["seed"])
    optim=torch.optim.Adam(net.parameters(),lr=LR,foreach=False)
    return net,optim


def update(net,optim,cfg,step):
    data=w.practice(cfg["seed"],step,cfg["mixed"])
    optim.zero_grad(set_to_none=True)
    out,_=net(data.x)
    loss=((out-data.y).square()*data.mask).sum()/data.mask.sum()
    loss.backward()
    size=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    optim.step()
    return dict(step=step,loss=float(loss.detach()),norm=float(size),stimulus=w.digest(data))


def save(folder,net,optim,cfg,step,history):
    assert history[-1]["step"]==step
    return write(folder,f"u{step:06}",dict(cfg=cfg,stamp=signature(cfg),model=net.state_dict(),
                 optimizer=optim.state_dict(),rng=torch.get_rng_state(),step=step,history=history))


def resume(item):
    payload=read(item,"cpu")
    cfg=payload["cfg"]
    assert payload["stamp"]==signature(cfg)
    net,optim=setup(cfg)
    net.load_state_dict(payload["model"],strict=True)
    optim.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["rng"])
    return net,optim,payload


@torch.no_grad()
def evaluate(net,trained):
    rows=[]
    for schedule in w.SCHEDULES:
        for reverse in (False,True):
            deck=w.test(schedule,reverse)
            for frozen in (False,True) if trained else (False,):
                values,after=net(deck.x,clamp=frozen)
                records=w.analyse(values,deck)
                summary=w.grades(records)
                gap=0.
                if schedule=="jitter8" and not frozen:
                    mid=deck.x.size(1)//2
                    a,h=net(deck.x[:,:mid])
                    b,last=net(deck.x[:,mid:],h.clone())
                    gap=ck.differences((torch.cat((a,b),1),last),(values,after))
                    assert gap<=1.e-6 and records==w.analyse(torch.cat((a,b),1),deck)
                rows.append(dict(schedule=schedule,reverse=reverse,clamp=frozen,stimulus=w.digest(deck),
                            ticks=deck.x.size(1),gap=gap,summary=summary,records=records))
    return rows


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not a.restore:
        assert a.arm in ARMS and a.seed in (1,2,3)
        cfg=dict(seed=a.seed,arm=a.arm,mixed=a.mixed,steps=w.STEPS,n=w.COUNT,t=w.LENGTH,lr=LR,
                 clip=1.,width=WIDTH,practice=w.PRACTICE,held=w.HELD,device="cpu",os_input=False,usd=0.)
        if getattr(a,"impulse",False):
            assert a.mixed
            cfg["impulse"]=True
        net,optim=setup(cfg)
        history=[]
    else:
        net,optim,payload=resume(a.restore)
        assert payload["step"]==MID
        cfg=payload["cfg"]
        history=payload["history"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    init=params(net)
    size=sum(p.numel() for p in net.parameters())
    assert size==(8+1+WIDTH)*WIDTH*3+(1+WIDTH)*6
    meta=dict(**cfg,parameters=size,start=init,resume=a.restore)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    started=time.perf_counter()
    if not a.restore:
        ck.record(folder/"before.json",evaluate(net,False))
    seconds=0.
    proof=None
    for j in range(len(history)+1,w.STEPS+1):
        before=time.perf_counter()
        entry=update(net,optim,cfg,j)
        history.append(entry)
        seconds+=time.perf_counter()-before
        ck.log(folder/"history.jsonl",entry)
        if j%100==0 or j==1:
            print(cfg["arm"],cfg["seed"],j,round(entry["loss"],6),round(seconds,1),flush=True)
        if j==MID:
            mid=save(folder,net,optim,cfg,j,history)
        if j==MID+10 and not a.restore:
            twin,opt,prior=resume(mid)
            check=[update(twin,opt,cfg,i) for i in range(MID+1,j+1)]
            assert history[-10:]==check and prior["step"]==MID
            gap=ck.differences((net.state_dict(),optim.state_dict()),(twin.state_dict(),opt.state_dict()))
            assert gap==0.
            proof=dict(gap=gap,checkpoint=mid,updates=10,history=True)
            ck.record(folder/"replay.json",proof)
    final=save(folder,net,optim,cfg,w.STEPS,history)
    trained,_,saved=resume(final)
    assert params(trained)==params(net)
    cases=evaluate(trained,True)
    ck.record(folder/"after.json",cases)
    main=[e["summary"] for e in cases if not e["reverse"] and not e["clamp"]]
    passed=all(e["passed"] for e in main)
    replay=None
    if a.restore:
        reference=read(str(Path(a.restore).parent.as_posix())+f"/u{w.STEPS:06}.pt","cpu")
        replay=ck.differences(reference,saved)
        assert replay==0.
    ck.record(folder/"beat.json",dict(**meta,proof=proof,full_restart=replay,checkpoint=final,sha256=fp(final),
               digest=params(trained),practice_proof=signature([r["stimulus"] for r in history]),
               first=history[0]["loss"],last=history[-1]["loss"],seconds=seconds,passed=passed,
               elapsed=time.perf_counter()-started))
    print(cfg["arm"],cfg["seed"],"complete",passed,[(r["familiar"],r["a_within"],r["b_within"],r["both"]) for r in main],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--seed",type=int,choices=(1,2,3))
    cli.add_argument("--mixed",action="store_true")
    cli.add_argument("--impulse",action="store_true")
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm",choices=ARMS)
    group.add_argument("--restore")
    run(cli.parse_args())
