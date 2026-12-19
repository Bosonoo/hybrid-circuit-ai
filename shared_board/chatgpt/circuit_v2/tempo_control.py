"""Three matched recurrent controls with independently verifiable optimiser state."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import beat_world as b
import checkpoint as ck
import fit_beat as f
import tempo_world as u
from trainer import now
from visit_full import fp


def update(net,optim,seed,index):
    task=u.practice(seed,index)
    optim.zero_grad(set_to_none=True)
    out,_=net(task.x)
    cost=((out-task.y).square()*task.mask).sum()/task.mask.sum()
    cost.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    optim.step()
    return dict(step=index,loss=float(cost.detach()),norm=float(norm),stimulus=b.digest(task))


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    then=time.perf_counter()
    cfg=dict(arm=a.arm,seed=a.seed,mixed=True,exchange=u.MIX,lr=f.LR,clip=1.,steps=b.STEPS,n=b.COUNT,
             ticks=b.LENGTH,width=f.WIDTH,practice=b.PRACTICE,device="cpu",os_input=False,usd=0.)
    net,optim=f.setup(cfg)
    count=sum(p.numel() for p in net.parameters())
    assert count==2526
    initial=f.params(net)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**cfg,at=now(),sources=ck.source(),initial=initial))
    history=[]
    for step in range(1,b.STEPS+1):
        mark=update(net,optim,a.seed,step)
        history.append(mark)
        ck.log(folder/"history.jsonl",mark)
        if step==f.MID:
            mid=f.save(folder,net,optim,cfg,step,history)
        if step==f.MID+10:
            twin,opt,record=f.resume(mid)
            assert record["cfg"]==cfg and record["history"]==history[:-10]
            same=[update(twin,opt,a.seed,i) for i in range(f.MID+1,step+1)]
            assert same==history[-10:]
            gap=ck.differences((net.state_dict(),optim.state_dict()),(twin.state_dict(),opt.state_dict()))
            assert gap==0.
            ck.record(folder/"replay.json",dict(seed=a.seed,arm=a.arm,checkpoint=mid,sha256=fp(mid),
                    gap=gap,first=f.MID+1,last=step,updates=10))
        if step%100==0:
            print(step,round(mark["loss"],7),round(time.perf_counter()-then,2),flush=True)
    path=f.save(folder,net,optim,cfg,step,history)
    loaded,opt,payload=f.resume(path)
    assert f.params(loaded)==f.params(net) and payload["history"]==history
    stamp=f.signature([s["stimulus"] for s in history])
    ck.record(folder/"control.json",dict(**cfg,initial=initial,parameters=count,parent=mid,
            sha256=fp(path),checkpoint=path,proof=stamp,digest=f.params(net),gap=gap,
            first=history[0]["loss"],last=history[-1]["loss"],seconds=time.perf_counter()-then))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--arm",choices=f.ARMS,required=True)
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    run(p.parse_args())
