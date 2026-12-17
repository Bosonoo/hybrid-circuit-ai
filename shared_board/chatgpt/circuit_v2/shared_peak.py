"""V2SETTLER. Carry the same joint peak measurement to all three contacts."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

import action_eval as ae
from actuator import FEATURES
import assembly
import checkpoint as ck
import linger
from rival_probe import rival
from settle import Settled,SettleEye,freeze
import surface as s


class PairedEye(SettleEye):
    def sample(self,obs,prev):
        p,v=super().sample(obs,prev)
        old=p.optical
        joint=rival(v,old[:,23])
        patch=p.local[:,5,0].flatten(1)
        gain=((patch-patch.mean(1,keepdim=True)).abs().amax(1)*3.4).clamp(0.,1.)
        curr=old.clone()
        curr[:,23]=joint
        curr[:,32+64+23]=joint*gain
        curr[:,32+FEATURES+15]=joint
        return p._replace(optical=curr),v


class Paired(Settled):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=PairedEye()


@torch.no_grad()
def matched(net,device,folder,origin=7510039):
    runner=None
    rows=[[],[]]
    optics=[]
    for j in range(10):
        seed=origin+j*1000
        masks=[[(1+(j*100+i)%3,k) for i in range(100)] for k in (s.NORMAL,s.TWINS)]
        tasks=[s.make(seed,layout,device,"dev") for layout in masks]
        assert torch.equal(tasks[0].screen.start,tasks[1].screen.start)
        assert torch.equal(tasks[0].cue,tasks[1].cue)
        assert torch.equal(tasks[0].screen.target,tasks[1].screen.target)
        if runner is None:
            runner=linger.Loop(net,tasks[0])
        for k,task in enumerate(tasks):
            state=s.start(net,task)
            obs,_=linger.observe(task,state._replace(t=state.t+25))
            p,_=net.retina.sample(obs,state.live.retina)
            optics.append((k,int((p.optical[:,23]>.55).sum())))
            tr=runner.run(task,state,128)
            rows[k].extend(ae.analyse(task,tr,j*100))
    table=ae.summarize(rows[0]+rows[1])
    ck.record(folder/"panel_twins.json",dict(epoch=origin,seed=net.core.seed,persistent=True,
              paired=True,summary=table,rows=rows[0]+rows[1],rival=optics))
    print("twins",table["negative"]["ok"],"of 1000, wrong/early/stuck",table["wrong"],
          table["early"],table["stuck"],"positive",sum(r["ok"] for r in rows[0]),flush=True)


@torch.no_grad()
def first_light(net,device,folder):
    # Diagnostic. Reconstruct the original dev rows with and without
    # the orthogonal peak current. No scene tags are passed to the eye.
    results=[]
    base=SettleEye().to(device)
    base.load_state_dict(net.retina.state_dict(),strict=True)
    for origin,i in ((7240033,2506),(7360033,2149),(7360033,2639)):
        j=i//100*100
        task=s.make(origin+j*10,ae.cases(500,1000)[j:j+100],device,"dev")
        initial=s.start(net,task)
        obs,_=linger.observe(task,initial._replace(t=initial.t+25))
        p,v=base.sample(obs,initial.live.retina)
        q,_=net.retina.sample(obs,initial.live.retina)
        a=i-j
        results.append(dict(origin=origin,index=i,ratio=float(p.optical[a,23]),
            absolute=float(q.optical[a,23]),width=int(task.screen.width[a]),low=bool(task.screen.low[a])))
    ck.record(folder/"twin_light.json",results)
    print("rival",results,flush=True)


def main(a):
    if a.verb=="freeze":
        net,item=freeze(a.checkpoint,a.name,cls=Paired,stage="pulse_peak",parent=Settled,
                        title="shared absolute and relative chromatic peak")
    else:
        item=a.checkpoint
        net,_=assembly.load(item,"cpu")
        ck.private(a.name).mkdir(exist_ok=False)
    out=ck.private(a.name)
    net.eval().to(a.device)
    ck.record(out/"settings.json",dict(seed=net.core.seed,checkpoint=item,tests=a.tests,device=a.device,
              sources=ck.source(),os_input=False,usd=0))
    for t in a.tests:
        if t=="optics":
            first_light(net,a.device,out)
        elif t=="twins":
            matched(net,a.device,out)
        else:
            linger.panel(net,a.device,out/("panel_"+t+".json"),full=t!="short",new=t=="extra",
                         origin={"fresh":7360033,"novel":7480033}.get(t))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("verb",choices=("freeze","check"))
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    tests=("optics","short","fresh","novel","twins","full","extra")
    p.add_argument("--tests",choices=tests,nargs="+",default=tests)
    main(p.parse_args())
