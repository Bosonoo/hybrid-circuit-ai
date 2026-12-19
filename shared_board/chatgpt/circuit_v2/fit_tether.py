"""Fit local character transitions from the original, hashed 384 histories."""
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
from folio_origin import practice
from join_union import neutral
import release
from signet import Signet
import tether as t
import thread_world as w
from trainer import now
from visit_full import fp,write


def examples(net,reference):
    digest=hashlib.sha256()
    out=[[] for _ in range(t.K)]
    for role,size,names,lessons in w.course():
        x,y,_=w.packet(role,size,lessons)
        for a in (x,y):
            digest.update(a.numpy().tobytes())
        trace=t.p.z.charge(torch.zeros(len(x),t.p.z.FEATURES),x,net.code,True)
        assert torch.equal(x==0,(x[:1]==0).expand_as(x))
        ends=(x[0]==0).nonzero().flatten()
        assert len(ends)==2*len(lessons)
        for turn,(_,kind) in enumerate(lessons):
            if kind!=1:
                continue
            start=int(ends[turn*2])+4  # first generated symbol, not its label
            stop=int(ends[turn*2+1])
            target=y[:,start:stop]
            assert torch.equal(target,target[:1].expand_as(target))
            at=(target[0]>=t.K).nonzero().flatten()
            assert len(at)==1
            end=start+int(at[0])
            k=int(y[0,end])-t.K
            assert k==w.ROLES.index(role) and end==stop-size-2
            # On the read tick the name has already been selected. No
            # example tries to predict a stored name from the role.
            features=trace[:,start:end,:t.WINDOW].reshape(-1,t.WINDOW)
            labels=x[:,start+1:end+1].flatten()
            out[k].append((features,labels))
    assert digest.hexdigest()==reference
    return out


def solve(groups):
    head=t.Sustain()
    rows=[]
    for k,items in enumerate(groups):
        x,y=(torch.cat(d) for d in zip(*items,strict=True))
        x=F.pad(x.double(),(0,1),value=1.)
        y=F.one_hot(y,t.p.t.VOCAB).double()
        reg=t.PENALTY*len(x)*torch.eye(t.WINDOW+1,dtype=torch.float64)
        reg[-1,-1]=0.
        answer=torch.linalg.solve(x.T @ x+reg,x.T @ y)
        assert answer.isfinite().all()
        head.response[k].copy_(answer.T.float())
        estimate=x @ answer
        peak,index=estimate.max(1)
        rows.append(dict(k=k,n=len(x),correct=int(index.eq(y.argmax(1)).sum()),
                  support=int((peak>=.8).sum()),minimum=float(peak.min())))
    return head.response,rows


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    prior=parent_check(o.checkpoint,"signet.json")
    dock,line=practice(prior,parent_check)
    net,source=assembly.load(o.checkpoint,"cpu")
    seed=net.core.seed
    assert type(net) is Signet and prior["seed"]==seed==dock["seed"]
    src=ck.source()
    cfg=replace(Config(**source["config"]),stage="rehearse_tether")
    meta=dict(seed=seed,stage=cfg.stage,parent=o.checkpoint,source=prior["sha256"],dock_sha=dock["sha256"],
         labels=line["teacher"],device="cpu",os_input=False,usd=0.,updates=0,solves=t.K,
         histories=384,ridge=t.PENALTY,window=t.WINDOW,additional=t.DIM)
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src))
    start=time.perf_counter()
    groups=examples(net.core,line["teacher"])
    result,rows=solve(groups)
    assert result.numel()==t.DIM and "core.hold.response" not in source["model"]
    elapsed=time.perf_counter()-start
    params=dict(source["model"])
    params["core.hold.response"]=result.detach()
    label=write(folder,"tether",dict(source,config=asdict(cfg),stamp=cfg.stamp(),model=params,
                                  assembly=meta,sources=src))
    test,state=assembly.load(label,"cpu")
    assert type(test) is t.Tether and state["assembly"]==meta
    assert ck.differences(params,test.state_dict())==0.
    dim=test.dimensions(test.initial(1))
    assert dim["state"]==prior["dimensions"]["state"]
    assert dim["additions"]==prior["dimensions"]["additions"]+t.DIM
    before,after=net.initial(2),test.initial(2)
    assert ck.differences(before,after)==0.
    gaps=[]
    for _ in range(2):
        obs=neutral(before)
        x,before,u=net.tick(obs,before)
        y,after,v=test.tick(obs,after)
        gaps.append(ck.differences((x,before,u),(y,after,v)))
    assert max(gaps)==0.
    ck.record(folder/"tether.json",dict(**meta,sha256=fp(label),checkpoint=label,verified=True,
               dimensions=dim,fit=rows,seconds=elapsed,neutral=gaps))
    fixtures=ae.fixtures(test,seed,o.checkpoint)
    ck.record(folder/"fixture.json",fixtures)
    ck.record(folder/"complete.json",dict(checkpoint=label,tests=len(fixtures)))
    print(seed,sum(r["n"] for r in rows),sum(r["correct"] for r in rows),min(r["minimum"] for r in rows),
         round(elapsed,3),gaps,sum(r["said"]==r["wanted"] for r in fixtures),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
