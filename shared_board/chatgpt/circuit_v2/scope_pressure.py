"""Observe failures without exposing the examiner's values to the circuit.

Run the exact original stream, keeping private hypothetical diagnostics in a
separate post-action tape. No changes to neural or simulator dynamics.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

import action_eval as ae
import assembly
from batch_pressure import SHARES
import checkpoint as ck
import contract as io
from interleave import transform
import linger
import pulse_fit
from rival_probe import rival
from runtime import copy
import surface as ui


FIELDS=("time","raw","applied","wanted","wrong","early","down","up","stable","inside",
        "steady","wear","grip","recovery","competitor","absolute","same","speed","motion",
        "light","loc","near_px","true_px","after_px","x","y","centre_x","centre_y",
        "base","adjusted","pressure","peak_dx","peak_colour")


class Monitor(linger.Loop):
    def step(self):
        self.net.capture_contact=True
        state=self.state
        after,p,y,t=linger.tick(self.net,self.task,state,self.roll)
        base=self.net.preview[:,0]
        self.net.preview=None
        self.net.capture_contact=False
        u=after.live.retina
        act=u.activity
        last,grip,wear,recovery,steady=act[:,70:75].unbind(1)
        speed=state.body.displacement.norm(dim=1)
        same=(-(state.live.retina.activity[:,6:70]-act[:,6:70]).square().mean(1)*1.e5).exp()
        motion=(state.body.cursor-after.body.cursor).norm(dim=1)
        idx=torch.arange(len(t.raw),device=t.raw.device)
        targets=self.task.screen.target
        target=targets[idx,(state.selected&(self.task.role==ui.DRAG)|(
                            state.finished&(self.task.role==ui.DRAG))).long()]
        near=(u.centre-state.body.cursor).norm(dim=1)
        actual=(target-state.body.cursor).norm(dim=1)
        old=p.optical[:,23]
        d=(u.peaks[:,:,:2]-u.peaks[:,:1,:2]).abs().amax(-1)
        colour=(u.peaks[:,:,3]-u.peaks[:,:,5]).abs()
        far=(colour*(d>12.)).argmax(1)
        logits=torch.logit(t.contact,eps=1.e-7)
        telemetry=torch.stack((t.step,t.raw,t.real,y.level,t.wrong,t.early,t.down,t.up,
             t.steady,t.hit,steady,wear,grip,recovery,old,rival(u,old),same,speed,motion,
             t.strength,t.loc,near,actual,t.distance,*state.body.cursor.unbind(1),
             *u.centre.unbind(1),base,logits,t.contact,d[idx,far],colour[idx,far]),1)
        copy(state,after)
        return p,y,t._replace(loc=telemetry)


def trial(net,d,device,case,index,origin):
    seed=d["config"]["seed"]
    lane=index
    if case=="training":
        group,lane={1:(5,47),2:(3,33)}[seed]
        block=d["step"]//8
        assert block=={1:1,2:3}[seed]
        previous=transform(d["ctx"],lambda z:z.to(device))
        ck.restore(d["random"],device)
        loop=None
        for j in range(group+1):
            task=pulse_fit.practice(seed,block,j,64,device)
            initial=ui.start(net,task,previous)
            if loop is None:
                loop=Monitor(net,task)
            order=np.random.default_rng(450001+seed+1000*block+10*j).permutation(64)
            roll=torch.as_tensor(order<round(SHARES[block]*64),device=device)
            tape=loop.run(task,initial,128,roll=roll)
            previous=io.detach(loop.state,True)
        assert bool(roll[lane])
    else:
        group=None
        n=64 if case=="short" else 100
        start=index//n*n
        if case=="twins":
            layout=[(1+(i+start)%3,ui.TWINS) for i in range(n)]
        else:
            layout=(ae.cases(64,128) if n==64 else ae.cases(500,1000))[start:start+n]
        task=ui.make(origin+start*10,layout,device,"dev")
        initial=ui.start(net,task)
        tape=Monitor(net,task).run(task,initial,128)
        lane=index-start
    z=tape.loc[lane].cpu().tolist()
    rows=[dict(zip(FIELDS,r,strict=True)) for r in z]
    return dict(seed=seed,step=d["step"],case=case,index=index,origin=origin,group=group,lane=lane,
        positions=task.screen.target[lane].tolist(),size=int(task.screen.width[lane]),
        appeared=int(task.screen.appear[lane]),start=initial.body.cursor[lane].tolist(),
        role=ui.ROLES[int(task.role[lane])],condition=ui.CONDITIONS[int(task.condition[lane])],
        edges=[j for j,r in enumerate(rows) if r["down"]],mismatch=sum(r["raw"]!=r["wanted"] for r in rows),
        rows=rows)


@torch.no_grad()
def main(a):
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    net,d=assembly.load(a.checkpoint,a.device)
    ck.record(out/"settings.json",dict(checkpoint=a.checkpoint,device=a.device,seed=net.core.seed,
              os_input=False,usd=0,sources=ck.source()))
    results=[]
    for key in a.cases:
        case,origin,index=key.split(",")
        row=trial(net,d,a.device,case,int(index),int(origin))
        results.append(row)
        print(key,row["edges"],row["mismatch"],flush=True)
    ck.record(out/"telemetry.json",results)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--cases",nargs="+",default=["training,0,0"])
    main(cli.parse_args())
