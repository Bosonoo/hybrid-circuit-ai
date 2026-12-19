"""Learn the acknowledgement preceding each actual spelling from the original, hashed 384 histories."""
import argparse
from dataclasses import asdict,replace
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import accord_exam as ae
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
from folio_origin import practice,restored,calibrated
from join_union import neutral
import release
from salute import Salute
from reconnect import Relink,count
from fit_tether import solve
import tether as t
import thread_world as w
from trainer import now
from visit_full import fp,write


def examples(net,reference):
    digest=hashlib.sha256()
    groups=[[] for _ in range(t.K)]
    for role,size,names,lessons in w.course():
        x,y,_=w.packet(role,size,lessons)
        digest.update(x.numpy().tobytes())
        digest.update(y.numpy().tobytes())
        trace=t.p.z.charge(torch.zeros(len(x),t.p.z.FEATURES),x,net.code,True)
        assert torch.equal(x==0,(x[:1]==0).expand_as(x))
        ends=(x[0]==0).nonzero().flatten()
        assert len(ends)==2*len(lessons)
        for turn,(_,kind) in enumerate(lessons):
            if kind!=2:
                continue
            start=int(ends[turn*2])+3
            stop=int(ends[turn*2+1])
            target=y[:,start:stop]
            assert torch.equal(target,target[:1].expand_as(target))
            at=(target[0]>=t.K).nonzero().flatten()
            assert len(at)==1
            end=start+int(at[0])
            k=int(y[0,end])-t.K
            assert k==w.ROLES.index(role) and end==stop-size-2
            f=trace[:,start:end,:t.WINDOW]
            labels=x[:,start+1:end+1]
            # Both the inputs and targets of the solve are independent
            # of the name in each varied practice block.
            assert torch.equal(f,f[:1].expand_as(f))
            assert torch.equal(labels,labels[:1].expand_as(labels))
            groups[k].append((f.reshape(-1,t.WINDOW),labels.flatten()))
    assert digest.hexdigest()==reference
    return groups


def cut(state):
    old=state.charges
    return state._replace(charges=old._replace(lkey=old.lkey[:,:-t.K]))


def check(base,net):
    a,b=base.initial(2),net.initial(2)
    gaps=[ck.differences(a,cut(b))]
    for _ in range(2):
        obs=neutral(a)
        x,a,u=base.tick(obs,a)
        y,b,v=net.tick(obs,b)
        gaps.append(ck.differences((x,a,u),(y,cut(b),v)))
    assert max(gaps)==0.
    # One practice line per lane, no scheduled write or supplied answer.
    # Cut the output weights and compare every retained CFB quantity.
    held=net.core.ack.response.clone()
    net.core.ack.response.zero_()
    role,size,_,lessons=next(iter(w.course()))
    x,_,_=w.packet(role,size,lessons[:2])
    x=x[:2]
    g=torch.Generator().manual_seed(9135)
    eye=torch.randn(2,x.shape[1],160,generator=g)
    valid=torch.ones_like(x,dtype=torch.bool)
    valid[1,1]=False
    first,output,top=base.core(eye,base.core.initial(2),x,valid)
    second,other,last=net.core(eye,net.core.initial(2),x,valid)
    aligned=second._replace(lkey=second.lkey[:,:-t.K])
    delta=ck.differences((first,output,top),(aligned,other,last))
    net.core.ack.response.copy_(held)
    assert delta==0.
    return dict(neutral=gaps,route=count(net.core),cut=delta,ticks=x.shape[1])


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    prior=parent_check(o.checkpoint,"case.json")
    old=restored(calibrated(prior,parent_check),parent_check)
    dock,line=practice(old,parent_check)
    net,source=assembly.load(o.checkpoint,"cpu")
    seed=net.core.seed
    assert type(net) is Relink and prior["seed"]==seed==dock["seed"]
    src=ck.source()
    cfg=replace(Config(**source["config"]),stage="rehearse_salute")
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=o.checkpoint,source=prior["sha256"],
         labels=line["teacher"],device="cpu",os_input=False,usd=0.,updates=0,solves=t.K,
         histories=384,ridge=t.PENALTY,window=t.WINDOW,added=t.DIM,thresholds=prior["thresholds"])
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src))
    start=time.perf_counter()
    groups=examples(net.core,line["teacher"])
    result,rows=solve(groups)
    assert result.numel()==t.DIM and "core.ack.response" not in source["model"]
    elapsed=time.perf_counter()-start
    params=dict(source["model"])
    params["core.ack.response"]=result.detach()
    label=write(folder,"deploy",dict(source,config=asdict(cfg),stamp=cfg.stamp(),model=params))
    test,state=assembly.load(label,"cpu")
    assert type(test) is Salute and count(test.core)==1
    dim=test.dimensions(test.initial(1))
    expected=dict(prior["dimensions"]["state"])
    expected["charges"]+=t.K
    assert dim["state"]==expected
    assert dim["additions"]==prior["dimensions"]["additions"]+t.DIM
    verification=check(net,test)
    assert ck.differences(params,test.state_dict())==0.
    fixture=ae.fixtures(test,seed,o.checkpoint)
    ck.record(folder/"fixture.json",fixture)
    record=dict(**meta,sha256=fp(label),checkpoint=label,verified=True,dimensions=dim,fit=rows,
                seconds=elapsed,check=verification,total_seconds=time.perf_counter()-start,
                legacy=sum(z["said"]==z["wanted"] for z in fixture),lost=sum(z["loss"] for z in fixture))
    ck.record(folder/"salute.json",record)
    print(seed,sum(r["n"] for r in rows),sum(r["correct"] for r in rows),min(r["minimum"] for r in rows),
         round(elapsed,3),verification,record["legacy"],record["lost"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
