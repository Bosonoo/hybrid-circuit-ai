"""Reuse the verified live practice of Draft. Change the permission projection only."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
import json
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np

import assembly
import balance
import checkpoint as ck
import contract as io
from draft import Draft,contacts
import draft_school as school
from fit_affirm import project
from fit_draft import drawscan,solve,RIDGE
from paper_window import Pad
from refocus import Refocus
from trainer import now
from visit_full import write,fp
from word_contact import unpack


def factorise(model,x,old,go):
    # Independent ridge targets. Old commands have no membership. Their
    # intrinsic transfer and denial words are unconstrained by the new verb.
    joined=torch.cat((contacts(x),contacts(old)))
    family=joined.new_zeros((len(joined),1))
    family[:len(x)]=1.
    positive=x.new_zeros(len(x),4)
    positive[:,3]=go
    matrix=model.retina.intent.weight
    matrix[:1].copy_(solve(joined,family))
    matrix[4:].copy_(solve(contacts(x),positive))


@torch.no_grad()
def run(a):
    start=time.perf_counter()
    school.verify()
    src=ck.source()
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net) is Draft and d["traces"]["digest"]==fp(d["traces"]["parent"])
    for name in ("draft","draft_school","fit_draft","affirm","fit_affirm","balance","weave","word_world",
                 "paper_window","contract","word_contact","fit_barrier","turn","linked"):
        assert src[name+".py"]==d["sources"][name+".py"],name
    seed=net.core.seed
    root=ck.locate(a.checkpoint).parent
    initial=json.loads((root/"school.json").read_text())
    assert initial["verified"] and initial["digest"]==fp(a.checkpoint) and initial["exact"]==256
    practice=json.loads((root/"practice.json").read_text())
    assert len(practice["lessons"])==8
    assert all(k["exact"]==32 and k["gap"]<1.e-5 and not any(k[w] for w in (
                     "motion","buttons","touched","keys","applied")) for k in practice["lessons"])
    model=Refocus(seed).eval()
    model.load_state_dict(net.state_dict(),strict=True)
    model.core.refresh()
    pad=Pad("cpu")
    samples=sum((school.practice(seed,j) for j in range(school.GROUPS)),[])
    x=project(model,pad,[s for s,_,_,_ in samples])
    old=project(model,pad,sum((balance.practice(seed,j)[0] for j in range(8)),[]))
    go=torch.tensor([z for _,_,_,z in samples],dtype=torch.float32)
    prev=unpack(d["ctx"]["live"].retina)[0]
    gap=float((x[-len(prev):]-prev).abs().max())
    assert gap<1.e-5 and len(old)==1024
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_refocus")
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
        device="cpu",sources=src,at=now(),ridge=RIDGE,learning="task membership and conditional pressure",
        pairs=school.pairs(False),solves=2,updates=0,os_input=False,usd=0))
    factorise(model,x,old,go)
    strength,vector,roles=model.retina.plan(x)
    old_gain=model.retina.plan(old)[0]
    assert torch.equal(model.retina.evidence(old),net.retina.evidence(old))
    for k,v in model.state_dict().items():
        if k=="retina.intent.weight":
            assert torch.equal(v[1:4],net.state_dict()[k][1:4])
        else:
            assert torch.equal(v,net.state_dict()[k]),k
    positive=go.bool()
    desired=torch.tensor(np.stack([school.vector(j,k) for _,j,k,_ in samples]),dtype=torch.float32)
    err=(vector[positive]-desired[positive]).norm(dim=1)
    press=strength[:,0]>.5
    info=dict(active=int(press.sum()),positive=int(positive.sum()),grant=int((press==positive).sum()),
        refusal=int((~press&~positive).sum()),drag=int((roles[positive].argmax(1)==3).sum()),
        old_press=int((old_gain>0.).sum()),pre_veto_old=int((model.retina.intent(contacts(old))[:,0]>.7).sum()),
        peak_error=float(err.max()),mean_error=float(err.mean()),feedback=model.return_gain.tolist(),
        min_grant=float(strength[positive].min()),max_deny=float(strength[~positive].max()))
    ck.record(folder/"practice.json",practice)
    data=dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=model.state_dict(),
        sources=src,random=ck.rng("cpu"),traces=dict(parent=a.checkpoint,digest=fp(a.checkpoint),
        updates=0,solves=2,learned=info))
    assert ck.position(cfg,data["step"])==data["stream_position"]
    pt=write(folder,"u000250",data)
    check,loaded=assembly.load(pt,"cpu")
    assert ck.differences(loaded["model"],model.state_dict())==0.
    assert ck.differences(d["ctx"],loaded["ctx"])==0.
    _,_,_,lit,again=drawscan(check,pad,samples[-32:],practice["lessons"][-1]["origin"],None)
    assert float((lit-prev).abs().max())<1.e-5
    result=dict(seed=seed,checkpoint=pt,digest=fp(pt),step=d["step"],inherited=True,
        solves=2,updates=0,verified=True,per_stream=data["stream_position"],exact=256,distinct=256,n=256,
        reused=True,gap=gap,after=again,learned=info,seconds=time.perf_counter()-start,usd=0,
        dimensions=check.dimensions(check.initial(1)))
    ck.record(folder/"school.json",result)
    print(pt,again,info,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
