"""Measure the original keyboard effects on the two familiar typefaces."""
from pathlib import Path
import argparse
from dataclasses import asdict,replace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from join_union import neutral
from paper_window import Pad
from scribe import Scribe,measure,row
from scriber import Scriber,brightness,support
from trainer import now
from visit_full import fp,write


EXAM=17722019


def indices(pad):
    original=[ord(c)-32 for c in pad.charset[1:]]
    other=sorted(set(range(95))-set(original))
    assert len(original)==64 and len(other)==31
    return torch.tensor(original+other,device=pad.device)


def calibrate(net,pad):
    order=indices(pad)
    first=pad.atlas[:2,order].reshape(-1,128)
    codes=net.compress(brightness(first)).reshape(2,95,8)
    net.known_ink.copy_(codes)
    values=measure(first).reshape(2,95,128).mean(0)
    assert torch.equal(values[:64],net.articulate.weight[:,1:].T)
    net.print_extra.copy_(values[64:])
    actual=pad.teacher[order[64:]]
    net.physical_extra[torch.arange(31),actual[:,0]+io.K*actual[:,1]]=1.
    active=torch.cat((net.receptor.weight[1:],net.physical_extra),0)
    assert (active.sum(1)==1).all() and active.sum(0).max()==1
    return codes


def assess(net,pad,seed):
    order=indices(pad)
    zeros=net.known_ink.new_zeros(1,95,8)
    x=net.known_ink.reshape(190,8)
    logits,valid,old=support(x,net.known_ink,zeros)
    training=(valid[:,0]&old[:,0]&(logits.argmax(1)==torch.arange(190)%95))
    g=torch.Generator().manual_seed(EXAM+seed)
    n=4096
    face=torch.randint(2,(n,),generator=g)
    target=torch.randint(95,(n,),generator=g)
    pos=torch.randint(32,(n,1),generator=g)
    background=torch.rand((n,1),generator=g)*.16+.1
    amplitude=torch.rand((n,1),generator=g)*.5+.055
    dark=torch.randint(2,(n,1),generator=g).bool()
    light=torch.where(dark,background,1.-background)
    amp=torch.where(dark,amplitude,-amplitude)
    part=light+amp*pad.atlas[face,order[target]].flatten(1)
    reads=[]
    for cells,p in zip(part.split(128),pos.split(128),strict=True):
        page=light.new_zeros(len(cells),128*128)
        j=torch.arange(128)
        k=128*(16+16*(p//16)+j//8)+8*(p%16)+j%8
        page.scatter_(1,k,cells)
        reads.append(row(page.view(-1,128,128),p))
    query=net.compress(brightness(torch.cat(reads)))
    read,present,_=support(query,net.known_ink,zeros)
    actual=read.argmax(1)
    test=(actual==target)&present[:,0]
    # Only after both original measurements. The contact weights never
    # receive any of the following held styles.
    extra=[]
    for style in range(2,len(pad.atlas)):
        patches=pad.atlas[style,order].flatten(1)
        signal=net.compress(brightness(patches))
        fresh,v,_=support(signal,net.known_ink,zeros)
        seen,accepted,_=support(signal,net.known_ink,signal[None])
        correct=torch.arange(95)
        diff=(signal[:,None]-signal[None]).square().sum(2).sqrt()
        diff.fill_diagonal_(float("inf"))
        extra.append(dict(style=style,samples=95,minimum=float(diff.min()),
             collision=int((diff.min(1).values<1.e-5).sum()),
             initial=int(v.sum()),initial_wrong=int(((fresh.argmax(1)!=correct)&v[:,0]).sum()),
             rebound=int(((seen.argmax(1)==correct)&accepted[:,0]).sum()),
             wrong=int(((seen.argmax(1)!=correct)&accepted[:,0]).sum())))
    return dict(practice=int(training.sum()),exposures=190,test=int(test.sum()),n=n,
          wrong=int(((actual!=target)&present[:,0]).sum()),held=extra,
          passed=bool(training.all() and test.all()))


@torch.no_grad()
def fit(a):
    source=parent_check(a.checkpoint,"scribe.json")
    assert source["scores"]["passed"]
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Scribe
    seed=parent.core.seed
    cfg=replace(io.Config(**d["config"]),stage="rehearse_scriber")
    src=ck.source()
    for k in ("page","mirror_edge","mirror","scribe","optical_links","tile_eye","local_order"):
        assert src[k+".py"]==d["sources"][k+".py"]
    net=assembly.architecture(cfg.stage)(seed)
    assert type(net) is Scriber
    missing,extra=net.load_state_dict(d["model"],strict=False)
    assert set(missing)=={"known_ink","print_extra","physical_extra"} and not extra
    net.core.refresh()
    net.eval()
    pad=Pad("cpu")
    calibrate(net,pad)
    state=net.initial(2)
    obs=neutral(state)
    x,q,t=net.tick(obs,state)
    gap=ck.differences((x,q[:-1],t),parent.tick(obs,parent.initial(2)))
    assert gap==0.
    results=assess(net,pad,seed)
    info=dict(seed=seed,stage=cfg.stage,exam=EXAM+seed,source=source["sha256"],
             checkpoint_parent=a.checkpoint,device="cpu",steps=0,usd=0,os_input=False)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,at=now(),config=asdict(cfg),sources=src))
    p=write(folder,"u000400",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                  sources=src,calibration=info))
    again,v=assembly.load(p,"cpu")
    assert all(torch.equal(x,v["model"][k]) for k,x in d["model"].items())
    assert ck.differences(again.tick(obs,again.initial(2)),(x,q,t))==0.
    dims=net.dimensions(state)
    assert dims["additions"]==source["dimensions"]["additions"]+2*95*8+31*(128+2*io.K)
    ck.record(folder/"scriber.json",dict(**info,checkpoint=p,sha256=fp(p),scores=results,
                 dimensions=dims,neutral=gap,verified=True))
    print(a.name,results,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    fit(p.parse_args())
