"""Adapter comparison using integer motion, no OS connection."""
import os
from pathlib import Path
import argparse
import sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import numpy as np

import runtime
import assembly
import contract as io
import checkpoint as ck
import world
import evaluate as e


class Quantized(runtime.Runner):
    def _eager(self):
        new,p,y,tr=runtime.rollout_step(self.net,self.ctx,self.scene,self.control,self.mode)
        before=self.ctx.body
        if self.mode=="learned":
            vel=io.limited(io.speed(tr.drive))*tr.move[:,None]
        elif self.mode=="fixed":
            vel=world.fixed(new.live.retina.centre,(new.live.retina.strength>.008)&
                            (p.optical[:,23]<.55),before.cursor)
        else:
            raise ValueError("Choose fixed or learned")
        action=io.Command(tr.move,vel,new.body.buttons,new.body.keys,tr.wheels)
        body=io.apply(before,action,integer=True)
        runtime.copy(self.ctx,new._replace(body=body))
        return p,y,tr._replace(cursor=body.cursor,v=body.displacement)


@torch.no_grad()
def panel(net,device,path,extra=80000):
    s=e.development(device,extra)
    s=s._replace(start=s.start.round())
    out=dict(seed=net.core.seed,scene=e.fingerprint(s),summary={},rows={})
    for runner,key in [(runtime.Runner,"continuous"),(Quantized,"integer")]:
        for mode in ("learned","fixed"):
            batch=53
            data=[]
            roll=None
            for i in range(0,len(s.kind),batch):
                group=world.Scenes(*(v[i:i+batch] for v in s))
                if roll is None:
                    roll=runner(net,group,mode)
                roll.setup(group,runtime.first(net,group))
                tr=roll.collect(128,False)
                if key=="integer":
                    assert torch.equal(tr.cursor,tr.cursor.round())
                scores=e.score(group,tr)
                for j,row in enumerate(scores):
                    row["index"]=i+j
                    row["drift"]=float((tr.cursor[j,-20:]-tr.cursor[j,-1]).norm(dim=-1).amax())
                    row["residual"]=float(roll.ctx.body.residual[j].norm())
                data.extend(scores)
            tab=e.summary(data)
            name=key+"_"+mode
            out["rows"][name]=data
            tab["tail_jumps"]=sum(r["drift"]>0 for r in data if r["kind"] in ("cold","later"))
            out["summary"][name]=tab
            print(name,tab["hits"],tab["quiet"],"hold",tab["median_hold"],"tail",tab["tail_jumps"],
                  "leap",tab["leap"],"bell",tab["bell"],"raw",tab["raw_device"],flush=True)
    ck.record(path,out)
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    a=cli.parse_args()
    model,base=assembly.load(a.checkpoint,a.device)
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(sources=ck.source(),parent=ck.reference(ck.locate(a.checkpoint))))
    panel(model,a.device,out/"integer.json")
