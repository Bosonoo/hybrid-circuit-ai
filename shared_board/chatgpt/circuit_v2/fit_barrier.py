"""Compare outcome-only and derived local labels at equal exposure."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
import json
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import assembly
import balance
from barrier import Barrier
import checkpoint as ck
import contract as io
from learn_support import targets
import paper_window as w
from trainer import now
from weave import Weave,move,replay,M
import word_world as env
from word_contact import unpack,D,BASE
from teach_words import printed


@torch.no_grad()
def frames(net,pad,texts):
    # Training and privileged diagnostics only. Group identical electrical
    # patterns to share gradients between repeated occurrences.
    width=max(map(len,texts))
    ids=torch.tensor([pad.encode(x)+[0]*(width-len(x)) for x in texts])
    active=net.spelling_active>.5
    x=torch.zeros(len(texts),D)
    prior=torch.zeros(len(texts),1,dtype=torch.bool)
    collected=[]
    positions=[]
    count=torch.zeros(len(texts),dtype=torch.long)
    for k in ids.unbind(1):
        letter=active[k]
        boundary=(prior&~letter).flatten()
        rows=torch.nonzero(boundary).flatten()
        if len(rows):
            collected.append(x[rows,:M])
            positions.append(torch.stack((rows,count[rows]),1))
            count[rows]+=1
        x=move(x,letter,prior,net.spelling_signs[k])
        prior=letter
    # If a comparator lost a final period, no trailing blank is read.
    all_at=torch.cat(positions)
    unique,index=torch.unique(torch.cat(collected),dim=0,return_inverse=True)
    lookup=torch.full((len(texts),max(int(count.max()),1)),-1,dtype=torch.long)
    lookup[all_at[:,0],all_at[:,1]]=index
    for i,line in enumerate(texts):
        if line and (line[-1].isalpha() or line[-1]=="'") and len(line)<width:
            lookup[i,count[i]-1]=-1
    assert torch.equal(x,replay(net,pad,texts))
    return x,F.normalize(unique,dim=1),lookup


def peak(activity,lookup):
    return activity[lookup].masked_fill(lookup<0,-torch.inf).amax(1)


@torch.no_grad()
def project(net,pad,texts):
    x,patterns,lookup=frames(net,pad,texts)
    w=net.retina.discharge
    local=F.linear(patterns,w.weight[:1,:M],w.bias[:1]).flatten()
    x[:,-1]=peak(local,lookup).sigmoid()
    return x


@torch.no_grad()
def test(net,pad,lines):
    sheet=env.sheet(pad,lines,env.PRACTICE+1009*7+net.core.seed)
    state,tape=w.Loop(net,pad,sheet).run(sheet,w.initial(net,sheet),env.FRAMES)
    words=printed(pad,tape)
    strings=[r["heard"] for r in words]
    exact=sum(a==b for a,b in zip(strings,lines))
    assert all(r["end"]==1 and not any(r[k] for k in ("buttons","motion","keys","applied")) for r in words)
    gap=float((project(net,pad,strings)-unpack(state.live.retina)[0]).abs().max())
    assert gap<1.e-5,gap
    return dict(tested=len(lines),gap=gap,exact=exact)


def fit(a):
    start=time.perf_counter()
    old,d=assembly.load(a.checkpoint,"cpu")
    assert type(old) is Weave
    src=ck.source()
    for k in ("weave","fit_weave","balance","word_contact","learn_support","inhibit","word_world"):
        assert d["sources"][k+".py"]==src[k+".py"]
    home=ck.locate(a.checkpoint).parent
    summary=json.loads((home/"summary.json").read_text())
    practice=json.loads((home/"practice.json").read_text())
    assert summary["verified"] and summary["after"]["gap"]<1.e-5 and summary["exact"]==summary["n"]==1024
    assert all(r["exact"]==128 and r["buttons"]==r["keys"]==r["motion"]==0 for r in practice["lessons"])
    seed=old.core.seed
    net=Barrier(seed).requires_grad_(False).eval()
    net.load_state_dict(old.state_dict(),strict=True)
    net.core.refresh()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_barrier")
    pad=w.Pad("cpu")
    groups=[balance.practice(seed,i) for i in range(8)]
    text=sum((q for q,_ in groups),[])
    y=torch.tensor([int(k) for _,roles in groups for k in roles])
    x,patterns,index=frames(net,pad,text)
    assert (index>=0).any(1).all()
    prev=unpack(d["ctx"]["live"].retina)[0]
    gap=float((x[-len(prev):]-prev).abs().max())
    assert gap<1.e-5
    if a.local:
        target,info=targets(index,y,len(patterns))
    else:
        target,info=(y==0).float(),dict(patterns=len(patterns))
    weight=.5*(target/target.sum()+(1.-target)/(1.-target).sum())
    layer=net.retina.discharge
    with torch.no_grad():
        layer.weight[0].zero_()
        layer.bias[0].zero_()
    params=[torch.nn.Parameter(torch.zeros(M)),torch.nn.Parameter(torch.zeros(1))]
    opt=torch.optim.Adam(params,lr=cfg.lr,foreach=False,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,config=asdict(cfg),at=now(),
        first=1,last=250,stage=cfg.stage,extra="exclusive training contacts" if a.local else "none",
        os_input=False,device="cpu",sources=src,observations_reused=True,usd=0))
    ck.record(folder/"practice.json",practice)

    @torch.no_grad()
    def count():
        q=x.clone()
        q[:,-1]=peak(patterns @ params[0]+params[1],index).sigmoid()
        return int((net.retina.evidence(q).argmax(1)==y).sum())

    first=count()
    for i in range(1,251):
        opt.zero_grad(set_to_none=True)
        z=patterns @ params[0]+params[1]
        pred=z if a.local else peak(z,index)
        loss=(F.binary_cross_entropy_with_logits(pred,target,reduction="none")*weight).sum()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i in (1,10,25,50,100,150,200,250):
            ck.log(folder/"steps.jsonl",dict(step=i,grad=float(grad),loss=float(loss.detach()),correct=count()))
    with torch.no_grad():
        layer.weight[0,:M].copy_(params[0])
        layer.bias[0].copy_(params[1][0])
    for name,t in net.state_dict().items():
        startrow=1 if name.startswith("retina.discharge.") else None
        if startrow:
            assert torch.equal(d["model"][name][startrow:],t[startrow:]),name
        else:
            assert torch.equal(d["model"][name],t),name
    reencoded=project(net,pad,text)
    assert int((net.retina.evidence(reencoded).argmax(1)==y).sum())==count()
    ctx=dict(d["ctx"])
    live=ctx["live"]
    act=live.retina.activity.clone()
    act[:,BASE+D-1]=reencoded[-len(act):,-1]
    ctx["live"]=live._replace(retina=live.retina._replace(activity=act))
    stats=dict(initial=first,final=count(),n=len(y),distinct=len(set(text)),reused=True,
        exact=len(y),keys=0,motion=0,buttons=0,practice_gap=gap,local_patterns=len(patterns),
        fitted=M+1,local=a.local,support=info)
    pt=ck.reference(ck.save(folder,net,opt,sched,ctx,d["scene"],cfg,250,src,dict(
          parent=a.checkpoint,practice=stats,parameter_view="retina.discharge row zero columns 0..511 and bias")))
    restored,new=assembly.load(pt,"cpu")
    assert ck.differences(restored.state_dict(),net.state_dict())==0.
    verified=test(restored,pad,text[-128:])
    ck.record(folder/"summary.json",dict(seed=seed,step=250,through=250,per_stream=448,verified=True,
        checkpoint=pt,**stats,after=verified,seconds=0.,elapsed=time.perf_counter()-start,usd=0))
    print(pt,stats,verified,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--local",action="store_true")
    fit(cli.parse_args())
