"""Calibrate positive support with only the previous action practice.

New training statistic, same earlier scan records and task labels.
The circuit never receives the labels, eligibility bits or these counts.
"""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from affirm import Affirm
import assembly
import balance
from barrier import Barrier
import checkpoint as ck
import contract as io
from cover_contact import calibrate,GAIN,THRESHOLD,RIDGE
from fit_barrier import frames,peak
from paper_window import Pad,Loop,initial
from teach_words import printed
from trainer import now
from unshade import Unshade
from visit_full import fp,write
from weave import M
from word_contact import unpack,D,BASE
import word_world as env


def collect(bits,required,eligible):
    active=torch.zeros_like(eligible)
    left=required.clone()
    count=bits[required].sum(0)
    contributions=[]
    while left.any():
        n=bits[left].sum(0)*eligible
        if not n.max():
            break
        i=int((n*(len(bits)+1)-count).argmax())
        assert not active[i]
        active[i]=True
        left&=~bits[:,i]
        contributions.append(int(n[i]))
    return active,dict(patterns=int(active.sum()),eligible=int(eligible.sum()),
         uncovered=int(left.sum()),counts=contributions)


def teach(index,n,labels):
    bits=torch.zeros(len(labels),n+1,dtype=torch.bool)
    bits.scatter_(1,index.masked_fill(index<0,n),True)
    bits=bits[:,:n]
    positive=labels>0
    kinds=sum(bits[labels==i].any(0).long() for i in (1,2,3))
    eligible=(bits[positive].sum(0)>=2)&(kinds>=1)&(kinds<3)
    act,first=collect(bits,positive,eligible)
    energized=bits[:,act].any(1)
    secondary=~positive&energized
    possible=(bits[~positive].sum(0)>=2)&~bits[positive].any(0)
    stop,second=collect(bits,secondary,possible)
    assert not (act&stop).any()
    return torch.stack((act,stop),1).float(),dict(patterns=n,inhibitory=int(stop.sum()),
        positive_seen=int(positive.sum()),denied_seen=int((~positive).sum()),
        require_veto=int(secondary.sum()),uncovered=first["uncovered"]+second["uncovered"],
        positive=first,negative=second)


def project(net,pad,text):
    x,patterns,index=frames(net,pad,text)
    x[:,-1]=peak(net.retina.pulse(patterns),index).clamp_min(0.)
    return x


def verify(net,pad,lines):
    sheet=env.sheet(pad,lines,env.PRACTICE+1009*7+net.core.seed)
    st,tape=Loop(net,pad,sheet).run(sheet,initial(net,sheet),env.FRAMES)
    real=printed(pad,tape)
    observed=[r["heard"] for r in real]
    exact=sum(u==v for u,v in zip(lines,observed,strict=True))
    assert all(r["end"]==1 and not any(r[k] for k in ("buttons","motion","applied","keys")) for r in real)
    gap=float((project(net,pad,observed)-unpack(st.live.retina)[0]).abs().max())
    assert exact==len(lines) and gap<1.e-5
    return dict(tested=len(lines),gap=gap,exact=exact)


@torch.no_grad()
def fit(a):
    started=time.perf_counter()
    src=ck.source()
    eye,d=assembly.load(a.checkpoint,"cpu")
    assert type(eye) is Unshade and fp(d["traces"]["parent"])==d["traces"]["digest"]
    _,parent=assembly.load(d["traces"]["parent"],"cpu")
    previous=parent["traces"]["parents"]["permission"]
    assert parent["traces"]["digests"]["permission"]==fp(previous)
    carrier,w=assembly.load(previous,"cpu")
    seed=eye.core.seed
    assert type(carrier) is Barrier and seed==carrier.core.seed
    assert w["traces"]["info"]["specific"]
    for key in ("word_contact.py","weave.py","balance.py","word_pairs.py","word_world.py","fit_barrier.py"):
        assert src[key]==d["sources"][key]==w["sources"][key]
    for key in ("linked.py","unshade.py","tile_margin.py","turn.py","cover_contact.py","barrier.py"):
        assert src[key]==d["sources"][key]
    origin=ck.locate(previous).parent
    record=json.loads((origin/"summary.json").read_text())
    practice=json.loads((origin/"practice.json").read_text())
    assert record["verified"] and record["n"]==record["exact"]==1024 and record["after"]["gap"]<1.e-5
    assert len(practice["lessons"])==8
    assert all(r["exact"]==128 and not any(r[k] for k in ("buttons","keys","motion","applied","touched"))
               for r in practice["lessons"])
    assert ck.differences(eye.retina.discharge.state_dict(),carrier.retina.discharge.state_dict())==0.
    model=Affirm(seed).eval()
    model.load_state_dict(eye.state_dict(),strict=True)
    model.core.refresh()
    pad=Pad("cpu")
    cfg=replace(io.Config(**w["config"]),stage="rehearse_affirm")
    records=[balance.practice(seed,j) for j in range(8)]
    text=sum((g for g,_ in records),[])
    labels=torch.tensor([int(k) for _,roles in records for k in roles])
    x,patterns,index=frames(model,pad,text)
    carry=unpack(w["ctx"]["live"].retina)[0]
    gap=float((x[-len(carry):,:-1]-carry[:,:-1]).abs().max())
    assert gap<1.e-5
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,practice=previous,
        device="cpu",sources=src,at=now(),threshold=THRESHOLD,gain=GAIN,ridge=RIDGE,
        solves=1,updates=0,os_input=False,usd=0))
    ck.record(folder/"practice.json",practice)
    from fit_barrier import project as old
    initial_count=int((eye.retina.evidence(old(eye,pad,text)).argmax(1)==labels).sum())
    target,info=teach(index,len(patterns),labels)
    new,b=calibrate(patterns,target)
    layer=model.retina.discharge
    assert new.shape==(M,2)
    layer.weight[0].copy_(new.T.contiguous().flatten())
    layer.bias[0]=b
    for k,v in model.state_dict().items():
        original=eye.state_dict()[k]
        assert torch.equal(v[1:],original[1:]) if k.startswith("retina.discharge.") else torch.equal(v,original)
    real=project(model,pad,text)
    final=int((model.retina.evidence(real).argmax(1)==labels).sum())
    ctx=dict(w["ctx"])
    st=ctx["live"]
    activity=st.retina.activity.clone()
    activity[:,BASE+D-1]=real[-len(activity):,-1]
    ctx["live"]=st._replace(retina=st.retina._replace(activity=activity))
    data=dict(w,config=asdict(cfg),stamp=cfg.stamp(),model=model.state_dict(),ctx=ctx,sources=src,
        optimizer={},scheduler={},random=ck.rng("cpu"),
        traces=dict(parent=a.checkpoint,digest=fp(a.checkpoint),previous=previous,
        practice_digest=fp(previous),updates=0,solves=1,info=info))
    assert ck.position(cfg,data["step"])==data["stream_position"]
    pt=write(folder,"u000250",data)
    rep,item=assembly.load(pt,"cpu")
    assert ck.differences(rep.state_dict(),model.state_dict())==0.
    assert ck.differences(item["ctx"],ctx)==0.
    tested=verify(rep,pad,text[-128:])
    result=dict(seed=seed,through=250,step=250,inherited=True,checkpoint=pt,
        updates=0,solves=1,verified=True,per_stream=data["stream_position"],n=len(text),
        exact=len(text),distinct=len(set(text)),local_patterns=len(patterns),support=info,initial=initial_count,
        final=final,practice_gap=gap,after=tested,reused=True,seconds=0.,elapsed=time.perf_counter()-started,
        keys=0,buttons=0,motion=0,dimensions=rep.dimensions(rep.initial(1)),usd=0)
    ck.record(folder/"summary.json",result)
    print(pt,initial_count,final,info,tested,flush=True)


def diagnostic(name,models):
    import cards
    from barrier_diag import assessment
    def run(net,pad,text):
        if isinstance(net,Affirm):
            return net.retina.evidence(project(net,pad,text))
        return assessment(net,pad,text)
    cards.project=run
    cards.run(argparse.Namespace(name=name,models=["v2power"]+models))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    g=cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint")
    g.add_argument("--diagnose",nargs="+")
    args=cli.parse_args()
    if args.diagnose:
        diagnostic(args.name,args.diagnose)
    else:
        fit(args)
