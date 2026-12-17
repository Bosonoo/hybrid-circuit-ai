"""Reproduce selected test trajectories from a scored button run.

A diagnostic records the raw proposal before applying the sandbox veto,
the actual hand, visible change and pressure. It verifies the measured
events against the saved panel. No screen or OS input APIs are used.
"""
import os
from pathlib import Path
import sys
import json
import argparse
import torch
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))

import checkpoint as ck
import assembly
import surface as s
import action_eval as ae
import linger
import contract as io
import runtime


class Monitor:
    def __init__(self,net):
        self.net=net

    def tick(self,obs,st):
        y,live,p=self.net.tick(obs,st)
        self.raw=y
        return y,live,p


def compact(t):
    return [round(float(v),4) for v in t]


@torch.no_grad()
def replay(item,panel,indices,device):
    net,d=assembly.load(item,device)
    model=Monitor(net)
    count=100 if panel["full"] else 64
    tasks=ae.cases(500,1000) if panel["full"] else ae.cases(64,128)
    groups=sorted(set(i//count for i in indices))
    output={}
    for g in groups:
        start=g*count
        local=[i for i in indices if start<=i<start+count]
        task=s.make(panel["epoch"]+10*start,tasks[start:start+count],device,"dev")
        if panel.get("shuffle"):
            task=task._replace(cue=task.cue.roll(1,0))
        # The complete original batch is reconstructed before cropping.
        # Use the same full batch in the replay to retain matrix shapes.
        st=s.start(net,task)
        tr=[]
        moves=[]
        currents=[]
        for t in range(128):
            before=st
            st,p,y,r=linger.tick(model,task,st,torch.ones_like(st.t,dtype=torch.bool))
            tr.append(r)
            currents.append(st.live.retina.activity[:,70:].clone())
            cmd=io.propose(model.raw,before.body)
            moves.append(torch.cat((cmd.velocity,cmd.move[:,None]),-1))
        trace=runtime.stack(tr)
        planned=torch.stack(moves,1)
        rows=ae.analyse(task,trace,start)
        for i in local:
            row=rows[i-start]
            old=panel["rows"][i]
            for k in ("index","role","condition","down","up","wrong","held_after","ok","first_failure"):
                if row[k]!=old[k]:
                    raise ValueError(f"Trace mismatch for case {i} in {k}. Current {row[k]} expected {old[k]}")
            a=i-start
            actual=trace.speed[a]
            planned_move=planned[a,:,2].bool()
            raw=trace.raw[a]
            output[i]=dict(verified=True,score=row,seed=net.core.seed,step=d["step"],
                width=int(task.screen.width[a]),low=bool(task.screen.low[a]),theme=int(task.screen.theme[a]),
                start=compact(task.screen.start[a]),appear=int(task.screen.appear[a]),
                targets=[compact(v) for v in task.screen.target[a]],
                current= [compact(v) for v in torch.stack(currents,1)[a]],
                positions=[compact(v) for v in trace.pos[a]],speed=compact(actual),
                pressure=compact(trace.contact[a]),raw=raw.int().tolist(),actual=trace.real[a].int().tolist(),
                confirmation=trace.steady[a].int().tolist(),want=trace.want[a].int().tolist(),
                visible_drag=trace.drag[a].int().tolist(),done=trace.done[a].int().tolist(),
                vision_error=compact(trace.loc[a]),distance=compact(trace.distance[a]),
                proposal_speed=compact(planned[a,:,:2].norm(dim=1)),proposed_move=planned_move.int().tolist(),
                blocked_movement=int((planned_move&(actual==0)).sum()),
                blocked_press=int((raw&~trace.real[a]).sum()))
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--panel-run",required=True)
    cli.add_argument("--set",choices=("full","extra","short"),default="full")
    cli.add_argument("--indices",type=int,nargs="+")
    cli.add_argument("--device",default="cpu")
    args=cli.parse_args()
    path=ck.locate(args.checkpoint)
    panel=ck.private(args.panel_run)/f"panel_{args.set}.json"
    data=json.loads(panel.read_bytes())
    assert data["persistent"]
    indices=args.indices or [r["index"] for r in data["rows"] if not r["ok"]][:10]
    assert all(0<=i<len(data["rows"]) for i in indices)
    dest=ck.private(args.name)
    dest.mkdir(exist_ok=False)
    result=replay(args.checkpoint,data,indices,args.device)
    ck.record(dest/"events.json",dict(checkpoint=ck.reference(path),panel=panel.parent.name+"/"+panel.name,os_input=False,
              sources=ck.source(),indices=indices,records=result))
    for i,x in result.items():
        r=x["score"]
        print(i,r["group"],r["first_failure"],r["down"],r["up"],"motion veto",x["blocked_movement"])
