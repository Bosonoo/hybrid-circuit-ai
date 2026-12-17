"""Rebuild one registered contact table and account for every example.

Only the frozen, pre-update circuit is used to rank practice episodes.
Predictions are recomputed on actual visited states. Confirm the resulting
updates against the unchanged already-saved continuation before interpreting.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F

import assembly
import batch_pressure as fit
import checkpoint as ck
from interleave import transform
from pulse_fit import Bench,practice,replay
from rehearse import collect,unpack
import surface as ui


class Record(Bench):
    def run(self,task,state,steps,training,roll):
        out=super().run(task,state,steps,training,roll)
        p,t,r=out
        self.audit.append((task.role,task.condition,roll,r[1],r[2],
                           state.body.buttons[:,0],self.state.body.buttons[:,0].clone()))
        return out


@torch.no_grad()
def analyse(net,table,items):
    role,kind,use,raw,actual,before,after=[torch.cat(x,0) for x in zip(*items)]
    packet,t=unpack(table)
    signal=net.compute(packet.optical).flatten()
    n=len(role)
    loss=fit.weights(t)*F.binary_cross_entropy_with_logits(signal,t.level,reduction="none")
    cost=loss.reshape(n,-1)
    per=cost.sum(1)
    miss=raw.bool()!=t.level.reshape_as(raw).bool()
    groups=[]
    for k in torch.unique(role):
        for j in torch.unique(kind):
            for u in (False,True):
                idx=(role==k)&(kind==j)&(use==u)
                if not idx.any():
                    continue
                groups.append(dict(role=ui.ROLES[int(k)],condition=ui.CONDITIONS[int(j)],
                    learner=u,n=int(idx.sum()),loss=float(per[idx].sum()),mismatch=int(miss[idx].sum())))
    detail=[]
    for i in per.argsort(descending=True)[:24].tolist():
        markers={}
        for name,x in (("raw",raw[i]),("applied",actual[i]),
                       ("teacher",t.level.reshape_as(actual)[i]),("denied",t.stop.reshape_as(raw)[i])):
            v=x.bool()
            new=torch.cat((v[:1],v[1:]!=v[:-1]))
            markers[name]=torch.where(new)[0].tolist()
        peak=int(cost[i].argmax())
        offset=i*cost.shape[1]+peak
        detail.append(dict(group=i//64,lane=i%64,role=ui.ROLES[int(role[i])],
            condition=ui.CONDITIONS[int(kind[i])],learner=bool(use[i]),loss=float(per[i]),
            missed=int(miss[i].sum()),started_held=bool(before[i]),ended_held=bool(after[i]),
            transitions=markers,peak=peak,peak_logit=float(signal[offset]),
            wanted=bool(t.level[offset]),bad_ticks=torch.where(miss[i])[0].tolist()))
    slices=dict(negative=t.stop,up=t.edge*(1.-t.level),down=t.edge*t.level,
                hold=(1.-t.edge)*t.level,off=(1.-t.edge)*(1.-t.level))
    roles={key:float((loss*mask).sum()) for key,mask in slices.items()}
    summary=dict(n=n,loss=float(per.sum()),worst=float(per.max()/per.sum()),
          top8=float(per.topk(8).values.sum()/per.sum()),learner=float(per[use].sum()/per.sum()),
          mismatches=int(miss.sum()),affected=int(miss.any(1).sum()),end=int(after.sum()),**roles)
    return dict(summary=summary,groups=groups,detail=detail)


def main(a):
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    net,d=assembly.load(a.checkpoint,a.device)
    seed=net.core.seed
    start=d["step"]
    assert start%8==0 and d["config"]["stage"] in ("pulse_newton","pulse_fresh","pulse_border")
    k=start//8
    src=ck.source()
    for key in ("batch_pressure","pulse","pulse_fit","linger","surface","rehearse","sensor","core","page"):
        assert src[key+".py"]==d["sources"][key+".py"]
    if d["config"]["stage"]=="pulse_fresh":
        assert src["fresh_pressure.py"]==d["sources"]["fresh_pressure.py"]
    if d["config"]["stage"]=="pulse_border":
        assert src["radius.py"]==d["sources"]["radius.py"]
    opt=fit.Damped(net.unlock())
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    opt.load_state_dict(d["optimizer"])
    sched.load_state_dict(d["scheduler"])
    state=transform(d["ctx"],lambda z:z.to(a.device))
    ck.restore(d["random"],a.device)
    Record.audit=[]
    data,st,task,stats=collect(net,seed,a.device,state,k,
          make=practice,fraction=fit.SHARES[k],check=replay,loop_cls=Record)
    report=analyse(net,data,Record.audit)
    t=fit.table_params(data)
    for _ in range(8):
        info=opt.step(t)
        sched.step()
    # Read the old output only after recomputing the fit.
    parent=ck.locate(a.checkpoint).parent
    ref=ck.reference(parent/f"u{start+8:06}.pt")
    _,target=assembly.load(ref,"cpu")
    saved=json.loads((parent/f"segment_{start+8}.json").read_text())
    keys=("proposed","actual","positive","stream_ticks","controlled","recompute","held_end")
    measured=dict(model=net.cpu().state_dict(),ctx=transform(st,lambda z:z.cpu()),
           scene=transform(task,lambda z:z.cpu()),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
           stream_position=d["stream_position"]+1024)
    gap={key:ck.differences(value,target[key]) for key,value in measured.items()}
    gap["stats"]=max(abs(stats[k]-saved[k]) for k in keys)
    ok=max(gap.values())<=1.e-6
    ck.record(out/"influence.json",dict(seed=seed,checkpoint=a.checkpoint,compared=ref,step=start+8,
               sources=src,gap=gap,passed=ok,**report))
    print("replay",gap,ok,report["summary"],flush=True)
    assert ok


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    main(p.parse_args())
