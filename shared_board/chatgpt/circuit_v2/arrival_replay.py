"""Read the hand's own projected error on real prefixes in the tools test.

Capture without intervening. A measured lag relative to the teacher is
available only in describe(), after our last command has been applied.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_run import proof
import assembly
import checkpoint as ck
import contract as io
from duet import D,clock
from house import LENGTH
import house_grade
import mini_windows as ui
from runtime import copy
from trainer import now
import two_ui
from visit_full import fp
import width_replay
import width_world as lab

TIMES=(0.,1.,2.,4.)
LENGTH_TEST=850


def estimate(net,live):
    v=live.slow.flatten(1)
    phase=v[:,D+5:D+6]
    total=v[:,D+3:D+5]
    weights=net.form(live.arm.features).reshape(len(v),LENGTH,4)
    fields=[]
    for ahead in TIMES:
        z=clock((phase+.020*ahead/net.interval[1]).clamp(0.,1.),net.spectrum)
        estimate=(z[:,:,None]*weights[:,:,:2]).sum(1)
        fields.append((estimate-total).norm(dim=1,keepdim=True))
    return torch.cat((phase,total,*fields),1)


class Probe(lab.Roll):
    def step(self):
        new,z=lab.tick(self.net,self.b,self.s)
        metrics=estimate(self.net,new.live)
        intention=new.live.priming.amax(1)
        last=self.s.live.priming.amax(1)
        start=self.s.body.cursor.clone()
        copy(self.s,new)
        return (start,z.after,z.side,z.speed,z.displacement,z.window,
                torch.maximum(z.pressure,z.right_level),metrics,intention,last)

    def sample(self,board,initial,n):
        copy(self.b,board)
        copy(self.s,initial)
        for j in range(n):
            if self.graph is None:
                row=self.step()
            else:
                self.graph.replay()
                row=self.trace
            if not j:
                storage=[t.new_empty((n,*t.shape)) for t in row]
            for x,y in zip(storage,row,strict=True):
                x[j].copy_(y)
        return [v.transpose(0,1).cpu() for v in storage]


def describe(tape,prior,config):
    start,end,side,previous,step,view,pulse,metric,priming,last=tape
    pressed=(side!=0)&(view==ui.SHEET)
    begun=pressed&~torch.cat((torch.zeros_like(pressed[:,:1]),pressed[:,:-1]),1)
    checks=[]
    for example in prior["examples"]:
        i=example["i"]
        if i>=len(start)//2:
            continue
        n=start.size(1)
        delta=(end[i]-torch.tensor(example["xy"][:n])).norm(dim=1).max().item()
        same=torch.equal(side[i],torch.tensor(example["fingers"][:n]))
        checks.append(dict(i=i,delta=delta,same=same,valid=same and delta<=.1))
    records=[]
    for i,item in enumerate(prior["rows"][:len(start)//2]):
        if not item["stroke"]["down"]:
            continue
        predicted=[j for j in item["stroke"]["down"] if j<start.size(1)]
        got=begun[i].nonzero().flatten().tolist()
        checks.append(dict(i=i,down=got,valid=got==predicted))
        real_sheet=(view[i]==ui.SHEET).nonzero().flatten()
        if not len(real_sheet):
            continue
        offset=start[i,real_sheet[0]]
        entries=house_grade.references(tuple(config[i]))[:,0]
        for m,j in enumerate(got[:5]):
            goal=offset+torch.tensor(entries[m])
            values=[]
            for t in range(max(0,j-4),min(j+7,start.size(1))):
                meta=metric[i,t]
                values.append(dict(dt=t-j,phase=float(meta[0]),intent=float(priming[i,t]),
                    incoming=float(last[i,t]),pulse=float(pulse[i,t]),local=meta[3:].tolist(),
                    old_speed=float(previous[i,t]),drive=float(step[i,t].norm()),
                    before=float((start[i,t]-goal).norm()),after=float((end[i,t]-goal).norm())))
            base=item["stroke"]["strokes"][m]
            records.append(dict(i=i,index=m,tick=j,stable=base["stable"],
                expected=base["start_error"],values=values))
    return dict(matches=checks,observations=records,
                valid=bool(checks and records and all(r["valid"] for r in checks)))


@torch.no_grad()
def run(a):
    original=ck.private(a.previous)
    cfg=json.loads((original/"settings.json").read_bytes())
    prior=json.loads((original/f"tools_{a.origin}_{a.arm}.json").read_bytes())
    assert prior["arm"]==a.arm and prior["origin"]==a.origin and cfg["digest"]==fp(cfg["checkpoint"])
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(previous=a.previous,seed=cfg["seed"],origin=a.origin,arm=a.arm,checkpoint=cfg["checkpoint"],
        digest=cfg["digest"],steps=LENGTH_TEST,at=now(),sources=ck.source(),device=a.device,
        times=TIMES,os_input=False,usd=0)
    ck.record(folder/"settings.json",meta)
    net,_=assembly.load(cfg["checkpoint"],a.device)
    board,state=width_replay.capture(net,a.device,a.origin,cfg["layouts"],a.arm)
    assert proof(board.frames)==prior["frames"]
    print("prefix ready",flush=True)
    sample=Probe(net,board,state).sample(board,state,LENGTH_TEST)
    config=lab.instructions(a.origin,cfg["layouts"],False)["features"]
    result=describe(sample,prior,config)
    ck.record(folder/"arrival.json",result)
    print(result["valid"],len(result["observations"]),[(r["i"],r["index"],r["tick"])
           for r in result["observations"] if not r["stable"]],flush=True)
    assert result["valid"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--previous",required=True)
    p.add_argument("--arm",choices=("base","reverse"),default="reverse")
    p.add_argument("--origin",type=int,default=lab.CHECK)
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    run(p.parse_args())
