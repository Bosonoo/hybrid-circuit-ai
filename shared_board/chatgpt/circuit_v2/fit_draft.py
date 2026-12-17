"""Teach relative focus from printed requests. No action trajectory is a policy input."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import assembly
from affirm import Affirm
import balance
import checkpoint as ck
import contract as io
from draft import Draft,contacts,UNIT
import draft_school as school
import paper_window as w
from teach_words import printed
from trainer import now
from visit_full import write,fp
from weave import replay
from word_contact import unpack
import word_world as env

RIDGE=.0001


def solve(x,y):
    x,y=x.double(),y.double()
    m=x.T@x+RIDGE*torch.eye(x.shape[1],dtype=x.dtype)
    return torch.linalg.solve(m,x.T@y).T.float()


def feedback(offset,seed):
    # Supervisors can see incomplete progress and endpoint. Only two shared
    # coefficients survive. No path, schedule or command table is retained.
    rng=torch.Generator().manual_seed(seed+school.FIRST)
    goal=offset.repeat(16,1)
    t=torch.rand((len(goal),1),generator=rng)*1.25
    movement=goal*t+torch.randn(goal.shape,generator=rng)*1.5
    goal[::8]=0.
    movement[::8]=0.
    x=torch.stack((goal,movement),2).reshape(-1,2)
    y=(goal-movement).reshape(-1,1)
    weights=solve(x,y)
    return weights[0],dict(n=len(x),rmse=float((x@weights.T-y).square().mean().sqrt()))


def drawscan(net,pad,samples,origin,before,reader=None):
    lines=[r[0] for r in samples]
    page=env.sheet(pad,lines,origin)
    start=w.initial(net,page,before)
    if reader is None:
        reader=w.Loop(net,pad,page)
    after,tape=reader.run(page,start,env.FRAMES)
    observed=printed(pad,tape)
    raw={k:sum(v[k] for v in observed) for k in ("keys","buttons","motion","applied")}
    lit=unpack(after.live.retina)[0]
    theory=replay(net,pad,lines)
    gap=float((theory[:,:-1]-lit[:,:-1]).abs().max())
    exact=sum(t["heard"]==s and t["end"]==1 for t,s in zip(observed,lines,strict=True))
    touched=int(not torch.equal(after.live.charges.links,start.live.charges.links))
    assert exact==len(lines) and gap<1.e-5 and not touched and not any(raw.values()),(exact,gap,raw,touched)
    return reader,after,page,lit,dict(origin=origin,exact=exact,gap=gap,touched=touched,**raw)


def projections(net,pad,seed,examples,x):
    old=sum((balance.practice(seed,j)[0] for j in range(8)),[])
    assert len(old)==1024
    previous=contacts(replay(net,pad,old))
    features=contacts(x)
    go=torch.tensor([v[-1] for v in examples],dtype=torch.float32)
    assigned=torch.tensor(np.stack([school.vector(d,k) for _,d,k,_ in examples]),dtype=torch.float32)
    length=assigned.norm(dim=1,keepdim=True)
    supervision=torch.cat((assigned/length,length/UNIT),1)
    positive=go.bool()
    arrow=solve(features[positive],supervision[positive])
    joined=torch.cat((features,previous))
    acts=joined.new_zeros(len(joined),5)
    acts[:len(features),0]=go
    acts[:len(features),-1]=go
    action=solve(joined,acts)
    matrix=torch.cat((action[:1],arrow,action[1:]))
    net.retina.intent.weight.copy_(matrix)
    gain,diagnostic=feedback(assigned[positive],seed)
    net.return_gain.copy_(gain)
    pressure,vector,roles=net.retina.plan(x)
    p=pressure[:,0]>.5
    err=(vector[positive]-assigned[positive]).norm(dim=1)
    q=joined@action[0]
    return dict(active=int(p.sum()),positive=int(positive.sum()),grant=int((p==positive).sum()),
        drag=int((roles[positive].argmax(1)==3).sum()),refusal=int((~p&~positive).sum()),
        pre_veto=int(((q[:len(go)]>.7)==positive).sum()),pre_veto_old=int((q[len(go):]>.7).sum()),
        old_max=float(q[len(go):].max()),peak_error=float(err.max()),mean_error=float(err.mean()),
        feedback=gain.tolist(),training=diagnostic)


@torch.no_grad()
def fit(a):
    started=time.perf_counter()
    school.verify()
    src=ck.source()
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net) is Affirm and fp(d["traces"]["parent"])==d["traces"]["digest"]
    for key in ("weave","balance","word_world","word_contact","affirm","fit_affirm","unshade",
                "page","paper_window","linked","turn","contract"):
        assert src[key+".py"]==d["sources"][key+".py"],key
    home=ck.locate(a.checkpoint).parent
    old=json.loads((home/"summary.json").read_text())
    prev=json.loads((home/"practice.json").read_text())
    assert old["verified"] and old["exact"]==old["n"]==1024 and old["after"]["gap"]<1.e-5
    assert len(prev["lessons"])==8 and all(r["exact"]==128 for r in prev["lessons"])
    seed=net.core.seed
    target=Draft(seed).eval()
    error=target.load_state_dict(net.state_dict(),strict=False)
    assert not error.unexpected_keys and set(error.missing_keys)=={"return_gain","retina.intent.weight"}
    target.core.refresh()
    cfg=io.Config(seed=seed,batch=32,ticks=env.FRAMES,stage="rehearse_draft",horizon=250,device="cpu")
    pad=w.Pad("cpu")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
        device="cpu",sources=src,at=now(),ridge=RIDGE,learning="two projections and return current",
        pairs=school.pairs(False),solves=3,updates=0,os_input=False,usd=0))
    reader=state=None
    signals=[]
    examples=[]
    records=[]
    for j in range(school.GROUPS):
        lesson=school.practice(seed,j)
        origin=school.FIRST+1009*j+seed
        before=state
        reader,state,sheet,lit,info=drawscan(net,pad,lesson,origin,before,reader)
        records.append(info)
        examples.extend(lesson)
        signals.append(lit)
        ck.log(folder/"scan.jsonl",info)
        print("practice",j,info,flush=True)
    ck.record(folder/"practice.json",dict(lessons=records))
    x=torch.cat(signals)
    learned=projections(target,pad,seed,examples,x)
    for k,v in net.state_dict().items():
        assert torch.equal(v,target.state_dict()[k]),k
    _,final,page,last,again=drawscan(target,pad,lesson,origin,before)
    assert torch.equal(last,signals[-1])
    data=dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=target.state_dict(),optimizer={},scheduler={},
        ctx=final._asdict(),scene=page._asdict(),stream_position=school.GROUPS*env.FRAMES,
        sources=src,random=ck.rng("cpu"),traces=dict(parent=a.checkpoint,digest=fp(a.checkpoint),
        updates=0,solves=3,learned=learned))
    assert ck.position(cfg,data["step"])==data["stream_position"]
    pt=write(folder,"u000250",data)
    restored,item=assembly.load(pt,"cpu")
    assert ck.differences(restored.state_dict(),target.state_dict())==0.
    assert ck.differences(item["ctx"],data["ctx"])==0.
    results=dict(seed=seed,checkpoint=pt,digest=fp(pt),step=d["step"],inherited=True,
        solves=3,updates=0,verified=True,per_stream=data["stream_position"],
        n=len(x),exact=sum(k["exact"] for k in records),after=again,distinct=len(set(z[0] for z in examples)),
        learned=learned,dimensions=restored.dimensions(restored.initial(1)),seconds=time.perf_counter()-started,usd=0)
    ck.record(folder/"school.json",results)
    print(json.dumps(results),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    fit(cli.parse_args())
