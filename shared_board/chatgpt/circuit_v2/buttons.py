"""Train/evaluate stage B. Input and output are confined to a simulated UI."""
from pathlib import Path
import os
import argparse
import sys
import time
from dataclasses import asdict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
import numpy as np

import checkpoint as ck
import contract as io
from actuator import Actuator,ToolVision
import surface as ui
from action_eval import Loop,panel
from trainer import now


def load_weights(item,device):
    with torch.serialization.safe_globals([ToolVision,ui.Task,ui.Stage]):
        d=ck.read(item)
    seed=d["config"]["seed"]
    ck.initialise(seed)
    net=Actuator(seed).start_from(d).to(device)
    return net,d


def batch_for(seed,u,n,device):
    key=1301047+seed+10*u
    return ui.make(key,ui.practice(n,key+437),device)


def objective(net,packet,targets,initial):
    q,power,top,motor=net.sequence(packet,initial)
    desired=targets.level
    z=power[...,0]
    ce=F.binary_cross_entropy_with_logits(z,desired,reduction="none")
    def avg(v,w):
        return (v*w).sum()/w.sum().clamp_min(1.)
    on=avg(ce,desired)
    off=avg(ce,1.-desired)
    edges=avg(ce,targets.edge)
    forbid=avg(ce,targets.stop)
    # Other pressure lines must remain up in the left-button block.
    idle=F.softplus(power[...,1:]).mean()
    shift=net.core.mix.contact.weight.square().mean()
    cost=2.*(.5*on+.5*off+edges)+.5*forbid+idle+.1*shift
    return cost,dict(on=on,off=off,edge=edges,forbid=forbid,idle=idle),z.sigmoid()


def train(args):
    parent=args.checkpoint or args.warm
    net,d=load_weights(parent,args.device)
    seed=d["config"]["seed"]
    cfg=io.Config(seed=seed,stage="buttons",batch=16,ticks=128,horizon=1000,lr=.0003,device=args.device)
    out=ck.private(args.name)
    out.mkdir(parents=True,exist_ok=False)
    source=ck.source()
    weights=net.unlock()
    opt=torch.optim.Adam(weights,lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1.)
    state=None
    done=0
    if args.checkpoint:
        assert d["stamp"]==cfg.stamp()
        for key in ("surface.py","buttons.py","action_eval.py","actuator.py","clocked.py","core.py"):
            if d["sources"][key]!=source[key]:
                raise ValueError("Source mismatch on "+key)
        done=d["step"]
        from interleave import transform
        state=transform(d["ctx"],lambda x:x.to(args.device))
        opt.load_state_dict(d["optimizer"])
        sched.load_state_dict(d["scheduler"])
        ck.restore(d["random"],args.device)
    elif not args.warm:
        raise ValueError("Need the previous phase")
    stop=args.until or cfg.horizon
    assert done<stop<=cfg.horizon
    ck.record(out/"settings.json",dict(run=args.name,parent=ck.reference(ck.locate(parent)),
        start=done+1,end=stop,sources=source,config=asdict(cfg),stamp=cfg.stamp(),
        dimensions=net.dimensions(net.initial(1)),at=now(),usd=0))
    loop=None
    wall=time.perf_counter()
    wall_train=0.
    for u in range(done+1,stop+1):
        t=time.perf_counter()
        task=batch_for(seed,u,cfg.batch,args.device)
        if loop is None:
            loop=Loop(net,task)
        st=ui.start(net,task,state)
        p=0. if u<=250 else .5 if u<=500 else .8 if u<=750 else 1.
        frac=np.random.default_rng(32003+10*u+seed).permutation(cfg.batch)<round(cfg.batch*p)
        opt.zero_grad(set_to_none=True)
        packet,targets,actions=loop.run(task,st,cfg.ticks,True,torch.as_tensor(frac,device=args.device))
        actual,raw,applied=actions
        state=io.detach(loop.state,True)
        with torch.enable_grad():
            cost,terms,pred=objective(net,packet,targets,st.live.charges)
            cost.backward()
            g=torch.nn.utils.clip_grad_norm_(weights,1.,error_if_nonfinite=True)
            mix=net.core.mix.contact.weight.grad.norm()
            head=net.switches.weight.grad.norm()
            opt.step()
            sched.step()
        metrics=dict(loss=cost,**terms,grad=g,mix=mix,head=head,positive=targets.level.mean(),
                 attempted=raw.float().mean(),applied=applied.float().mean(),
                 replay=(pred.detach()-actual).abs().max(),end_hold=state.body.buttons[:,0].sum())
        row=dict(step=u,**dict(zip(metrics,torch.stack([v.detach() for v in metrics.values()]).tolist())))
        row["seconds"]=time.perf_counter()-t
        wall_train+=row["seconds"]
        ck.log(out/"steps.jsonl",row)
        if u in (1,2,10,stop) or u%50==0:
            print(now(),u,"loss %.3f desired %.4f actual %.4f mix %.4g replay %.3g"%
                   (row["loss"],row["positive"],row["attempted"],row["mix"],row["replay"]),flush=True)
        if u%250==0 or u==stop:
            saved=ck.save(out,net,opt,sched,state,task,cfg,u,source,{})
            if u%250==0:
                panel(net,args.device,out/f"panel_{u}.json")
    report=dict(from_step=done+1,through=stop,wall=time.perf_counter()-wall,seconds=wall_train,
             rate=(stop-done)*cfg.batch*cfg.ticks/wall_train,checkpoint=ck.reference(saved),usd=0)
    ck.record(out/"summary.json",report)
    print(report,flush=True)


def verify(args):
    from runtime import tensors
    net,d=load_weights(args.checkpoint or args.warm,args.device)
    task=batch_for(1,37,16,args.device)
    start=ui.start(net,task)
    test=ui.observe(task,start)[0]
    targets=task.screen.target.roll(1,0)
    foil=task._replace(role=task.role.roll(2,0),screen=task.screen._replace(target=targets))
    other=ui.observe(foil,start)[0]
    with torch.no_grad():
        y,a=net(test,start.live)
        yy,aa=net(other,start.live)
        result=dict(hidden_invariant=all(torch.equal(x,z) for x,z in
                    zip(tensors((y,a)),tensors((yy,aa)),strict=True)),
                    observation_equal=ck.differences(test,other)==0)
        assert all(result.values())
        # A visible activation test is separate from a success test.
        net.eval()
        loop=Loop(net,task)
        p,t,actions=loop.run(task,start,32,True,torch.zeros_like(task.role).bool())
        result.update(dimensions=net.dimensions(net.initial(1)),evidence=list(p.optical.shape),
                      active_labels=int(t.level.sum()),charge_delta=float((a.charges.v4-start.live.charges.v4).abs().max()))
    net.unlock()
    cost,parts,pred=objective(net,p,t,start.live.charges)
    cost.backward()
    result.update(grad=float(net.core.mix.contact.weight.grad.norm()),loss=float(cost.detach()),
                  replay=float((actions[0]-pred.detach()).abs().max()))
    assert result["grad"]>0 and result["replay"]<1.e-4
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"verify.json",result)
    print(result)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("verb",choices=("train","resume","evaluate","check"))
    cli.add_argument("--name",required=True)
    cli.add_argument("--warm")
    cli.add_argument("--checkpoint")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--until",type=int)
    cli.add_argument("--full",action="store_true")
    cli.add_argument("--new",action="store_true")
    cli.add_argument("--shuffle",action="store_true")
    args=cli.parse_args()
    if args.verb in ("train","resume"):
        if (args.verb=="train")!=bool(args.warm) or bool(args.warm)==bool(args.checkpoint):
            cli.error("Pass --warm for train or --checkpoint for resume")
        train(args)
    elif args.verb=="check":
        verify(args)
    else:
        net,d=load_weights(args.checkpoint or args.warm,args.device)
        out=ck.private(args.name)
        out.mkdir(parents=True,exist_ok=False)
        ck.record(out/"settings.json",dict(sources=ck.source(),parent=ck.reference(ck.locate(args.checkpoint or args.warm))))
        panel(net,args.device,out/"panel.json",args.full,args.new,args.shuffle)


if __name__=="__main__":
    main()
