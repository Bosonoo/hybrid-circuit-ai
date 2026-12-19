"""Paired training and timing assessment. Store first sign events per trial."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import beat_world as b
import checkpoint as ck
import chime as c
from chime_boundary import Boundary,pair_index
import chime_world as w
import fit_beat as f
import offgrid as o
import tempo as m
import tempo_world as u
from trainer import now
from visit_full import write,read,fp


def build(seed):
    suite={}
    parents={}
    for arm in m.ARMS:
        tuned=None
        if arm in c.TRAINED:
            label=arm.removeprefix("learn_")
            item=f"v2tempo{label}{seed}"
            cfg=json.loads((ck.private(item)/"control.json").read_bytes())
            assert cfg["arm"]==label and cfg["seed"]==seed and cfg["exchange"]==u.MIX
            assert cfg["sha256"]==fp(cfg["checkpoint"]) and cfg["gap"]==0.
            tuned,_,payload=f.resume(cfg["checkpoint"])
            assert f.params(tuned)==cfg["digest"] and payload["step"]==b.STEPS==cfg["steps"]
            assert cfg["proof"]==f.signature([z["stimulus"] for z in payload["history"]])
            parents[arm]=cfg
        suite[arm]=m.Bank(arm,seed,tuned).eval().requires_grad_(False)
    return suite,parents


def fit(folder,suite,parents,seed):
    statistics={a:c.Statistics() for a in suite}
    crossings={a:Boundary() for a in suite}
    proof=[]
    seconds={a:0. for a in suite}
    for index in range(1,b.STEPS+1):
        task=u.practice(seed,index)
        proof.append(b.digest(task))
        chosen=pair_index(task)
        for k,net in suite.items():
            start=time.perf_counter()
            feat,_=net.channels(task.x)
            statistics[k].observe(feat,task.y,task.mask)
            crossings[k].add(feat,chosen)
            seconds[k]+=time.perf_counter()-start
            if index==1 and k in c.TRAINED:
                predicted,_=net.trained(task.x)
                assert torch.equal(predicted,net.trained.read(feat))
        if index%100==0:
            print("paired",index,flush=True)
    complete=f.signature(proof)
    assert all(z["proof"]==complete for z in parents.values())
    fitted={}
    for k,net in suite.items():
        first=time.perf_counter()
        stats=statistics[k]
        initial=stats.solve()
        solved,notes=crossings[k].solve(stats,initial)
        net.readout.copy_(solved)
        frozen=parents[k]["parameters"]-150 if k in parents else 0
        seconds[k]+=time.perf_counter()-first
        fitted[k]=dict(seconds=seconds[k],readout=net.readout.numel(),trained=frozen,
                       clipping=stats.saturated,penalty=c.RIDGE,objective=notes,
                       observations=stats.gram[:,-1,-1].tolist())
    ck.record(folder/"fit.json",dict(history=proof,proof=complete,fitted=fitted))
    return complete


def analyse(output,task,track):
    rows,marks=o.analyse(output,task)
    if track=="chime":
        extra=w.counts(b.analyse(output,task))
        assert marks["both"]==extra["both"] and marks["exact"]==extra["both_exact"]
        marks.update({k:extra[k] for k in ("add","short","familiar","long","beyond")})
        marks["passed"]=marks["passed"] and extra["complete"]
    else:
        marks.update(add=None,short=None,familiar=None,long=None,beyond=None)
    signs=output[:,:,1:3].detach().cpu().numpy()<=0.
    time=np.arange(signs.shape[1])[None,:,None]
    early=signs&(time<task.starts[:,None,:])
    back=(signs[:,:-1]&~signs[:,1:])&(time[:,:-1]>=task.starts[:,None,:])
    for r,p,q in zip(rows,early,back,strict=True):
        r["precue"]=p.sum(0).tolist()
        r["reversal"]=q.sum(0).tolist()
    marks.update(early=int(early.any((1,2)).sum()),early_contacts=int(early.sum()),
             reversals=int(back.any((1,2)).sum()),backsteps=int(back.sum()),
             available=int((task.starts>0).sum()))
    marks["strict"]=marks["passed"] and marks["closest"]>=.8*marks["n"]
    return rows,marks


def cut(suite):
    task=u.fresh("20uneven",True)
    j=30
    start=task.ms[np.arange(o.N),task.starts[:,1]]
    assert np.all(start<task.ms[:,j])
    saved={}
    for k,net in suite.items():
        whole,end=net.signals(task.x)
        front,state=net.signals(task.x[:,:j])
        rest,last=net.signals(task.x[:,j:],state.clone())
        gap=ck.differences((whole,end),({v:torch.cat((front[v],rest[v]),1) for v in whole},last))
        assert gap<=1.e-6
        for v in whole:
            assert torch.equal(whole[v][:,:,1:3]<=0.,torch.cat((front[v],rest[v]),1)[:,:,1:3]<=0.)
        steps=[]
        current=state
        for sample in task.x[:,j:j+10].split(1,1):
            out,current=net.signals(sample,current)
            steps.append((out,current))
        saved[k]=dict(model=net.state_dict(),state=state,expected=steps,split=gap)
    return dict(world=b.digest(task),j=j,states=saved)


def verify(folder,prior,suite):
    payload=read(prior["checkpoint"],"cpu")
    task=u.fresh("20uneven",True)
    assert payload["world"]==b.digest(task)
    items=[]
    for k,net in suite.items():
        p=payload["states"][k]
        net.load_state_dict(p["model"],strict=True)
        current=p["state"]
        errors=[]
        for i,(want,ref) in enumerate(p["expected"],payload["j"]):
            out,current=net.signals(task.x[:,i:i+1],current)
            assert all(torch.equal(out[z][:,:,1:3]<=0.,want[z][:,:,1:3]<=0.) for z in want)
            errors.append(ck.differences((out,current),(want,ref)))
        items.append(dict(arm=k,n=len(task.x),ticks=len(errors),max_error=max(errors),split=p["split"]))
    ck.record(folder/"replay.json",dict(seed=prior["seed"],sha256=prior["sha256"],items=items))
    assert all(x["ticks"]==10 and x["max_error"]==0. for x in items)
    print("exact continuation",len(items),flush=True)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started=time.perf_counter()
    suite,parents=build(a.seed)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=a.seed,arms=m.ARMS,parents=parents,n=b.COUNT,ticks=b.LENGTH,batches=b.STEPS,
              exchange=u.MIX,fresh=u.TEST,charge=c.CHARGE*.25,os_input=False,usd=0.,device="cpu")
    ck.record(folder/"settings.json",dict(**meta,at=now(),previous=a.previous,sources=ck.source()))
    if a.previous:
        origin=json.loads((ck.private(a.previous)/"tempo.json").read_bytes())
        assert origin["seed"]==a.seed and origin["sha256"]==fp(origin["checkpoint"])
        return verify(folder,origin,suite)
    history=fit(folder,suite,parents,a.seed)
    point=write(folder,"fitted",cut(suite))
    panels=[]
    for track,group,clock,deck in u.tests():
        world=b.digest(deck)
        raw=[]
        for arm,net in suite.items():
            timer=time.perf_counter()
            signals,_=net.signals(deck.x)
            elapsed=time.perf_counter()-timer
            for name,out in signals.items():
                rows,scores=analyse(out,deck,track)
                raw.append(dict(arm=name,rows=rows))
                panels.append(dict(track=track,group=group,clock=clock,arm=name,world=world,
                         shared_seconds=elapsed,**scores))
        ck.record(folder/f"{track}_{group}_{clock}.json",dict(world=world,arms=raw))
        if len(panels)%100==0:
            print("scores",len(panels),flush=True)
    assert len(panels)==460
    ck.record(folder/"tempo.json",dict(**meta,proof=history,checkpoint=point,sha256=fp(point),panels=panels,
             seconds=time.perf_counter()-started))
    for group in ("ordinary","reversed"):
        print(group,[z["both"] for z in panels if z["arm"]=="charge" and z["track"]=="fresh" and z["group"]==group])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    p.add_argument("--previous")
    run(p.parse_args())
