"""One-block button experiments. Always score the actuator's own rollout."""
from pathlib import Path
import argparse
import time
import os
import sys
from dataclasses import asdict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import terminal
from terminal import Terminal
from action_eval import Loop,panel
from buttons import batch_for,objective
import surface as ui
import contract as io
import checkpoint as ck
from interleave import transform
from trainer import now


def learn(args,kind="tap",cls=Terminal,loss=objective,lr=.0003,make=batch_for,decode=panel):
    item=args.checkpoint or args.warm
    net,d=terminal.load(item,args.device,cls)
    seed=net.core.seed
    cfg=io.Config(seed=seed,stage=kind,batch=16,ticks=128,horizon=1000,lr=lr,device=args.device)
    weights=net.unlock()
    opt=torch.optim.Adam(weights,lr=cfg.lr,foreach=False)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:1.)
    source=ck.source()
    done=0
    state=None
    if args.checkpoint:
        assert d["stamp"]==cfg.stamp()
        for key in ["surface.py","core.py","terminal.py","buttons.py","fit_contact.py","action_eval.py","actuator.py",
                    "clocked.py",Path(sys.argv[0]).name]:
            if source[key]!=d["sources"][key]:
                raise ValueError("Source mismatch on "+key)
        done=d["step"]
        state=transform(d["ctx"],lambda z:z.to(args.device))
        opt.load_state_dict(d["optimizer"])
        schedule.load_state_dict(d["scheduler"])
        ck.restore(d["random"],args.device)
    else:
        # Each phase starts an independent sandbox experiment.
        # Never restore a pressed physical device.
        assert args.warm
    stop=args.until or cfg.horizon
    assert done<stop<=cfg.horizon
    out=ck.private(args.name)
    out.mkdir(parents=True,exist_ok=False)
    ck.record(out/"settings.json",dict(parent=ck.reference(ck.locate(item)),start=done+1,end=stop,
        sources=source,config=asdict(cfg),stamp=cfg.stamp(),dimensions=net.dimensions(net.initial(1)),
        at=now(),usd=0))
    loop=None
    elapsed=0.
    wall=time.perf_counter()
    for u in range(done+1,stop+1):
        start=time.perf_counter()
        task=make(seed,u,cfg.batch,args.device)
        if loop is None:
            loop=Loop(net,task)
        st=ui.start(net,task,state)
        frac=(0.,.5,.8,1.)[(u-1)//250]
        selected=np.random.default_rng(32003+10*u+seed).permutation(cfg.batch)<round(frac*cfg.batch)
        opt.zero_grad(set_to_none=True)
        packets,labels,actions=loop.run(task,st,cfg.ticks,True,torch.as_tensor(selected,device=args.device))
        proposed,raw,applied=actions
        state=io.detach(loop.state,True)
        cost,components,pred=loss(net,packets,labels,st.live.charges)
        cost.backward()
        gn=torch.nn.utils.clip_grad_norm_(weights,1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        stats=dict(loss=cost,grad=gn,**components,desired=labels.level.mean(),attempts=raw.float().mean(),
                   actual=applied.float().mean(),held_end=state.body.buttons[:,0].sum(),
                   replay=(pred.detach()-proposed).abs().max())
        row=dict(step=u,**dict(zip(stats,torch.stack([x.detach() for x in stats.values()]).tolist())))
        row["seconds"]=time.perf_counter()-start
        elapsed+=row["seconds"]
        ck.log(out/"steps.jsonl",row)
        if u%50==0 or u in (done+1,2,10,stop):
            print(now(),u,"loss %.4f target %.3f attempts %.3f held %.0f replay %.3g"%
                 (row["loss"],row["desired"],row["attempts"],row["held_end"],row["replay"]),flush=True)
        if u%250==0 or u==stop:
            saved=ck.save(out,net,opt,schedule,state,task,cfg,u,source,{})
            if u%250==0:
                decode(net,args.device,out/f"panel_{u}.json")
    report=dict(from_step=done+1,through=stop,wall=time.perf_counter()-wall,seconds=elapsed,
          rate=(stop-done)*cfg.batch*cfg.ticks/elapsed,checkpoint=ck.reference(saved),usd=0)
    ck.record(out/"summary.json",report)
    print(report,flush=True)


def cli():
    p=argparse.ArgumentParser()
    p.add_argument("verb",choices=("train","evaluate","resume","check"))
    p.add_argument("--name",required=True)
    p.add_argument("--warm")
    p.add_argument("--checkpoint")
    p.add_argument("--until",type=int)
    p.add_argument("--device",default="cuda")
    p.add_argument("--full",action="store_true")
    p.add_argument("--new",action="store_true")
    p.add_argument("--shuffle",action="store_true")
    p.add_argument("--disconnect",action="store_true")
    args=p.parse_args()
    if bool(args.warm)==bool(args.checkpoint) or (args.verb=="train" and not args.warm) or (args.verb=="resume" and not args.checkpoint):
        p.error("Use a phase parent with --warm or an existing run with --checkpoint")
    return args


def test(args,cls=Terminal,decode=panel):
    src=args.checkpoint or args.warm
    net,d=terminal.load(src,args.device,cls)
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    net.disconnect=args.disconnect
    ck.record(out/"settings.json",dict(parent=ck.reference(ck.locate(src)),seed=net.core.seed,
        at=now(),cut=args.disconnect,sources=ck.source()))
    if args.verb=="evaluate":
        return decode(net,args.device,out/"panel.json",args.full,args.new,args.shuffle)
    from runtime import tensors
    import buttons
    task=batch_for(1,37,16,args.device)
    state=ui.start(net,task)
    foil=task._replace(role=task.role.roll(7,0),screen=task.screen._replace(target=task.screen.target.roll(5,0)))
    with torch.no_grad():
        a=net(ui.observe(task,state)[0],state.live)
        b=net(ui.observe(foil,state)[0],state.live)
        assert ck.differences(a,b)==0.
    loop=Loop(net,task)
    p,y,tr=loop.run(task,state,64,True,torch.zeros_like(task.role).bool())
    net.unlock()
    cost,_,pred=objective(net,p,y,state.live.charges)
    cost.backward()
    result=dict(hidden_invariant=True,grad=float(net.core.mix.contact.weight.grad.norm()),
         replay=float((pred.detach()-tr[0]).abs().max()),desired=int(y.level.sum()),
         dimensions=net.dimensions(state.live))
    ck.record(out/"checks.json",result)
    assert result["grad"]>0 and result["replay"]<1.e-4
    print(result)


if __name__=="__main__":
    args=cli()
    if args.verb in ("train","resume"):
        learn(args)
    else:
        test(args)
