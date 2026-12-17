"""Diagnostic only. Inspect pressure along identical teacher button trajectories."""
import argparse
from pathlib import Path
import os
import sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import assembly
import checkpoint as ck
import surface as ui
from runtime import stack


@torch.no_grad()
def trajectory(net,task,horizon=100):
    forced=torch.zeros_like(task.role,dtype=torch.bool)
    st=ui.start(net,task)
    rows=[]
    measured=[]
    for j in range(horizon):
        st,p,labels,record=ui.tick(net,task,st,forced)
        rows.append(record)
        measured.append(st.live.charges.v4)
    r=stack(rows)
    voltage=torch.stack(measured,1)
    return ui.Record(*(x.cpu().numpy() for x in r)),voltage.cpu().numpy()


def summarize(task,r,v):
    report={}
    previous=np.zeros_like(r.real)
    previous[:,1:]=r.real[:,:-1]
    forb=r.disallowed
    allowed=~forb
    ready=~previous&allowed&r.want.astype(bool)
    stop=previous&~r.want.astype(bool)
    wait=~previous&~r.want.astype(bool)&allowed
    hold=previous&~stop
    def stats(w):
        q=r.contact[w]
        return dict(n=len(q),raw=int(r.raw[w].sum()),correct=int((r.raw[w]==r.want[w]).sum()),
            min=float(q.min()) if len(q) else None,mean=float(q.mean()) if len(q) else None,
            max=float(q.max()) if len(q) else None)
    for role in range(4):
        which=task.role.cpu().numpy()[:,None]==role
        phase=dict(denied=forb,approach=wait&~r.hit,settle=wait&r.hit,
             press=ready,hold=hold,release=stop)
        report[ui.ROLES[role]]={k:stats(w&which) for k,w in phase.items()}
    report["voltage"]=dict(below_01=float((v<.01).mean()),above_99=float((v>.99).mean()),
         mean=float(v.mean()),sd=float(v.std()),sd_between_samples=float(v.std(axis=(0,1)).mean()))
    events=[]
    for i in range(len(task.role)):
        px=np.flatnonzero(r.down[i])
        up=np.flatnonzero(r.up[i])
        press0=int(px[0]) if len(px) else None
        release=int(up[-1]) if len(up) else None
        raw0=np.flatnonzero(r.raw[i])
        record=dict(index=i,role=ui.ROLES[int(task.role[i])],condition=ui.CONDITIONS[int(task.condition[i])],
             first_raw=int(raw0[0]) if len(raw0) else None,first_ideal=press0,last_ideal_up=release)
        if i<8:
            record.update(pressure=r.contact[i].round(4).tolist(),dist=r.distance[i].round(2).tolist(),
                     speed=r.speed[i].round(2).tolist(),requested=r.want[i].tolist())
        events.append(record)
    return dict(summary=report,events=events)


def main(args):
    roles=[(i,ui.NORMAL) for i in range(4)]+[(ui.DRAG,ui.ABORT),(ui.SINGLE,ui.PREVIEW),
             (ui.DOUBLE,ui.REVOKE),(ui.SINGLE,ui.TWINS)]
    task=ui.make(1825439,roles*8,args.device,"dev")
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(sources=ck.source(),arms=args.checkpoints,
             teacher_buttons=True,exposure="64 layouts x 100 ticks",seed=1825439))
    for i,item in enumerate(args.checkpoints):
        net,d=assembly.load(item,args.device)
        r,v=trajectory(net,task)
        x=summarize(task,r,v)
        ck.record(out/f"arm_{i}.json",dict(checkpoint=ck.reference(ck.locate(item)),seed=net.core.seed,**x))
        z=x["summary"]
        print(item,{k:[(w["correct"],w["n"]) for w in z[k].values()] for k in ui.ROLES[:4]},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoints",nargs="+",required=True)
    p.add_argument("--device",default="cpu")
    main(p.parse_args())
