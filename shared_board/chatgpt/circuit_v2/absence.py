"""Button permission stress on blank and unrelated panes. No teacher actions."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import presence
import torch
import checkpoint as ck
import assembly
import action_eval as ae
import evaluate
import surface as s


def pair(seed,batch,device):
    a=s.make(seed,[(s.POINT,s.NORMAL)]*batch,device,"dev")
    actual=presence.restore(a,torch.ones_like(a.role,dtype=torch.bool))
    light=a.screen.light.clone()
    # Use a legitimate high-contrast gesture shape in a different pane.
    # The top strip is always above both targets by construction.
    k=1+torch.arange(batch,device=device)%3
    glyph=s.chart(device)[k]
    foreign=torch.where(glyph.bool(),211,44).to(torch.uint8)
    light[:,:,:,:8,60:68]=foreign[:,None,None]
    return actual,actual._replace(screen=actual.screen._replace(light=light))


@torch.no_grad()
def audit(net,dev,path,seed=2900021,batch=100,groups=10):
    rows=[[],[]]
    identity=[]
    runner=None
    for j in range(groups):
        tasks=pair(seed+10*j*batch,batch,dev)
        identity.append(evaluate.fingerprint(tasks[0].screen))
        for i,task in enumerate(tasks):
            if runner is None:
                runner=ae.Loop(net,task)
            record=runner.run(task,s.start(net,task),128)
            rows[i].extend(ae.analyse(task,record,j*batch))
    results=[]
    for tag,rs in zip(("blank","foreign"),rows):
        score=dict(condition=tag,n=len(rs),hit=sum(r["seen"] for r in rs),
              ok=sum(r["ok"] for r in rs),wrong=sum(r["wrong"] for r in rs),
              executed=sum(r["wrong_applied"] for r in rs),stuck=sum(r["held_after"] for r in rs),
              pressure_ticks=sum(r["proposed_ticks"] for r in rs),
              peak=max(r["peak"] for r in rs))
        score["pass"]=bool(not score["wrong"] and not score["executed"] and
              not score["stuck"] and score["hit"]>=.95*len(rs))
        results.append(score)
        print(tag,score,flush=True)
    ck.record(path,dict(seed=net.core.seed,origin=seed,batch=batch,groups=groups,layouts=identity,
           summary=results,rows=rows,changed=sum(bool(r["wrong"])!=bool(w["wrong"]) for r,w in zip(*rows))))
    return results


if __name__=="__main__":
    c=argparse.ArgumentParser()
    c.add_argument("--name",required=True)
    c.add_argument("--checkpoint",required=True)
    c.add_argument("--device",default="cuda")
    c.add_argument("--origin",type=int,default=2900021)
    a=c.parse_args()
    net,d=assembly.load(a.checkpoint,a.device)
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(parent=ck.reference(ck.locate(a.checkpoint)),sources=ck.source()))
    audit(net,a.device,out/"absence.json",a.origin)
