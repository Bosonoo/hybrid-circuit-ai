"""Freeze GREET, add the six temporary write contacts, compare predecessors."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import fit_salute as fit
from fit_salute import ck,ae,assembly,Config,parent_check,neutral,release,Salute,count,w,now,fp,write
from folio_origin import lesson
from restate import Restate


def compare(base,net):
    a,b=base.initial(2),net.initial(2)
    gaps=[ck.differences(a,fit.cut(b))]
    for _ in range(2):
        obs=neutral(a)
        x,a,u=base.tick(obs,a)
        y,b,v=net.tick(obs,b)
        gaps.append(ck.differences((x,a,u),(y,fit.cut(b),v)))
    assert max(gaps)==0.
    # Two identical practice exchanges, one masked beat in one lane.
    # The ablation must preserve every other state and logit through both.
    role,size,_,lessons=next(iter(w.course()))
    x,_,_=w.packet(role,size,lessons[:2])
    x=torch.cat((x[:2],x[:2]),1)
    noise=torch.randn(2,x.shape[1],160,generator=torch.Generator().manual_seed(9135))
    valid=torch.ones_like(x,dtype=torch.bool)
    valid[1,1]=False
    first,output,top=base.core(noise,base.core.initial(2),x,valid)
    net.core.disconnect_repeat=True
    try:
        second,other,last=net.core(noise,net.core.initial(2),x,valid)
    finally:
        net.core.disconnect_repeat=False
    retained=second._replace(lkey=second.lkey[:,:-6])
    delta=ck.differences((first,output,top),(retained,other,last))
    assert delta==0. and count(net.core)==1
    return dict(neutral=gaps,route=1,cut=delta,ticks=x.shape[1])


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    original=parent_check(a.checkpoint,"greet.json")
    lesson(original,parent_check)
    base,d=assembly.load(a.checkpoint,"cpu")
    seed=base.core.seed
    assert type(base) is Salute and original["seed"]==seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(Config(**d["config"]),stage="rehearse_restate")
    info=dict(stage=cfg.stage,checkpoint_parent=a.checkpoint,seed=seed,source=original["sha256"],
              thresholds=original["thresholds"],device="cpu",os_input=False,updates=0,added=0,usd=0.)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    started=time.perf_counter()
    label=write(folder,"deploy",dict(d,config=asdict(cfg),stamp=cfg.stamp()))
    model,_=assembly.load(label,"cpu")
    assert type(model) is Restate and ck.differences(base.state_dict(),model.state_dict())==0.
    control=compare(base,model)
    rows=ae.fixtures(model,seed,a.checkpoint)
    ck.record(folder/"fixture.json",rows)
    metric=dict(**info,checkpoint=label,sha256=fp(label),verified=True,check=control,
                dimensions=model.dimensions(model.initial(1)),weight_gap=0.,
                legacy=sum(r["said"]==r["wanted"] for r in rows),lost=sum(r["loss"] for r in rows),
                seconds=time.perf_counter()-started)
    assert lesson(metric,parent_check)==lesson(original,parent_check)
    ck.record(folder/"restate.json",metric)
    print("frozen",seed,metric["legacy"],metric["lost"],control,metric["seconds"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
