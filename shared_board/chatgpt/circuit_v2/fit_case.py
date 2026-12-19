"""Practice the 64 printable currents on recorded physical histories.

The deployment graph is unchanged. Parameter selection and target labels
are restricted to this training module. The exam replays the full loop.
"""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
import time
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import accord_exam as ae
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from folio_origin import restored
from join_union import neutral
import mirror_window as ui
import page_fit
import penpal as pp
from reconnect import Relink,count
import release
from trainer import now
from visit_full import fp,write


ORIGIN=23010017
SEED=23030029
STEPS=256
BATCH=4


def messages():
    rows=[]
    for j,(role,_,names) in enumerate(pp.world.practice()):
        line,_=pp.q.tell(names,role,j%2)[0]
        rows.append("Q: "+line+"\nA: ")
    assert len(rows)==len(set(rows))==24
    return rows


@torch.no_grad()
def collect(net,pad):
    """No supplied action to the rollout. Retain currents for a later loss."""
    page=ui.sheet(pad,messages(),ORIGIN,"clean",ui.palette(pad))
    live=ui.begin(net,page)
    original=net.key_logits
    taps=[]
    examples=[]
    def tap(v,t):
        taps.append((v.detach().clone(),t.detach().clone()))
        return original(v,t)
    assert "key_logits" not in vars(net)
    net.key_logits=tap
    try:
        for tick in range(ui.TICKS):
            held=live.body.keys
            live,audit=ui.step(net,pad,page,live)
            assert len(taps)==1
            v,x=taps.pop()
            active=audit[:,ui.EVENTS.index("request")]>.5
            assert torch.equal(x[:,192],4.*held[:,:io.K].amax(1))
            assert torch.equal(x[:,193],4.*held[:,io.K])
            if active.any():
                examples.append((v[active],x[active,:64],x[active,192:],held[active]))
    finally:
        del net.key_logits
    return tuple(torch.cat(z) for z in zip(*examples,strict=True))


def targets(pad,held,ids):
    # Keyworld indices start with the space at zero. A label is used in
    # the loss only. It cannot change the next state of the rollout.
    state=SimpleNamespace(body=SimpleNamespace(keys=held))
    key,shift=pad.labels(state,torch.ones_like(ids,dtype=torch.bool),ids)
    mods=F.pad(shift[:,None],(0,3))
    return key,mods


def loss(net,pad,learning,exposure,g):
    v,focus,body,held=learning
    idx=torch.randint(len(v),(BATCH*64,),generator=g)
    desired=torch.arange(64).repeat(BATCH)
    projection=net.articulate.weight[:,1:].T[desired]
    x=torch.cat((focus[idx],projection,body[idx]),1)
    out=net.key_logits(v[idx],x)
    key,mods=targets(pad,held[idx],exposure[desired])
    a,b=out.split((io.K+1,4),1)
    cost=F.cross_entropy(a,key)+F.binary_cross_entropy_with_logits(b,mods)
    return cost,dict(key=int((a.argmax(1)==key).sum()),shift=int(((b[:,0]>0)==mods[:,0]).sum()))


def statistics(net,pad,examples,letters,seed):
    g=torch.Generator().manual_seed(seed)
    with torch.no_grad():
        scores=[]
        for _ in range(16):
            val,counts=loss(net,pad,examples,letters,g)
            scores.append(dict(loss=float(val),**counts))
        return dict(n=16*BATCH*64,loss=sum(x["loss"] for x in scores)/16,
              **{k:sum(x[k] for x in scores) for k in ("key","shift")})


def practice(net,pad,cfg,folder,meta,src,learning,letters,control=None):
    net.requires_grad_(False)
    p=net.articulate.weight.requires_grad_(True)
    opt=torch.optim.Adam([p],lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    g=torch.Generator().manual_seed(meta["origin"])
    start=0
    history=[]
    if control is not None:
        start=control["step"]
        assert start==128 and control["assembly"]==meta
        opt.load_state_dict(control["optimizer"])
        sched.load_state_dict(control["scheduler"])
        g.set_state(control["draw"])
        history=list(control["history"])
        assert ck.differences(control["examples"],learning)==0.
    snapshots=[]
    for i in range(start+1,STEPS+1):
        opt.zero_grad(set_to_none=True)
        cost,m=loss(net,pad,learning,letters,g)
        cost.backward()
        assert not p.grad[:,0].any()
        norm=torch.nn.utils.clip_grad_norm_([p],1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i==1 or i%16==0:
            history.append(dict(step=i,loss=float(cost.detach()),norm=float(norm),**m))
        if control is None and i in (128,STEPS):
            write(folder,f"u{i:06}",dict(config=asdict(cfg),stamp=cfg.stamp(),step=i,assembly=meta,
                model=net.state_dict(),examples=learning,optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),draw=g.get_state(),release=release.MANIFEST,
                random=ck.rng("cpu"),history=history,sources=src))
        if 129<=i<=138:
            snapshots.append((p.detach().clone(),cost.detach().clone(),dict(m),g.get_state()))
    return history,snapshots


@torch.no_grad()
def compare(base,net):
    old=base.state_dict()
    new=net.state_dict()
    changed=[k for k,v in new.items() if not torch.equal(v,old[k])]
    assert changed==["articulate.weight"] and set(old)==set(new)
    d=(new[changed[0]]-old[changed[0]]).abs()
    assert not d[:,0].any()
    a,b=base.initial(2),net.initial(2)
    gaps=[ck.differences(a,b)]
    for _ in range(2):
        obs=neutral(a)
        x,a,u=base.tick(obs,a)
        y,b,v=net.tick(obs,b)
        gaps.append(ck.differences((x,a,u),(y,b,v)))
    assert max(gaps)==0.
    return dict(maximum=float(d.max()),changed=int((d!=0).sum()),nonzero_cols=int((d.amax(0)>0).sum()),
                neutral=gaps,scope=changed,route=count(net.core))


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    prior=parent_check(a.checkpoint,"relink.json")
    restored(prior,parent_check)
    net,state=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    assert type(net) is Relink and count(net.core)==1 and prior["seed"]==seed
    cfg=replace(io.Config(**state["config"]),stage="rehearse_case",lr=.003,device="cpu",
                horizon=STEPS,batch=BATCH*64)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=prior["sha256"],
              contexts=24,exposure=ORIGIN,origin=SEED+seed,updates=STEPS,batch=BATCH*64,
              lr=cfg.lr,clip=1.,device="cpu",os_input=False,usd=0.,added=0,eligible=8192,
              thresholds=prior["thresholds"])
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,practice=messages()))
    start=time.perf_counter()
    pad=pp.Pad("cpu")
    learning=collect(net,pad)
    letters=torch.tensor([ord(v)-32 for v in page_fit.symbols()[1:]])
    assert letters.shape==(64,)
    stats=statistics(net,pad,learning,letters,SEED-1)
    history,snapshots=practice(net,pad,cfg,folder,meta,src,learning,letters)
    seconds=time.perf_counter()-start
    resume,control=assembly.load(a.name+"/u000128.pt","cpu")
    same,again=practice(resume,pad,cfg,folder,meta,src,learning,letters,control)
    assert same==history and len(again)==len(snapshots)==10
    for first,second in zip(again,snapshots,strict=True):
        for x,y in zip(first,second,strict=True):
            assert (x==y if isinstance(x,dict) else torch.equal(x,y))
    assert ck.differences(net.state_dict(),resume.state_dict())==0.
    # Only numerical weights and loader fields are needed for the closed loop.
    path=write(folder,"deploy",dict(config=asdict(cfg),stamp=cfg.stamp(),step=STEPS,
                                  model=net.state_dict(),release=release.MANIFEST))
    test,export=assembly.load(path,"cpu")
    assert ck.differences(net.state_dict(),test.state_dict())==0.
    base,_=assembly.load(a.checkpoint,"cpu")
    check=compare(base,test)
    final=statistics(test,pad,learning,letters,SEED-1)
    dim=test.dimensions(test.initial(1))
    assert dim==prior["dimensions"]
    fixture=ae.fixtures(test,seed,a.checkpoint)
    ck.record(folder/"fixture.json",fixture)
    record=dict(**meta,verified=True,checkpoint=path,sha256=fp(path),dimensions=dim,check=check,
        seconds=seconds,exemplars=len(learning[0]),replay=10,restore_gap=0.,history=history,
        first=stats,last=final,legacy=sum(z["said"]==z["wanted"] for z in fixture),
        lost=sum(z["loss"] for z in fixture),total_seconds=time.perf_counter()-start)
    ck.record(folder/"case.json",record)
    print(seed,stats,final,check,"old",record["legacy"],"loss",record["lost"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
