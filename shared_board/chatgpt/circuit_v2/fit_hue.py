"""Can the 6,144 original mutable links drive selective spectral attention?"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import balance
import checkpoint as ck
import contract as io
from draft import contacts
import draft_school as lines
from fit_affirm import project
from fit_draft import drawscan,solve,RIDGE
from hue import Hue
import hue_world as world
import paper_window as w
import read_reply as rr
from tight_wave import Tight
from trainer import now
from visit_full import write,fp,TOTAL
import wave_school as waves
import word_world as env


def minimum(x,y):
    x=x.double()
    eye=torch.eye(len(x),dtype=x.dtype)
    return (x.T@torch.linalg.solve(x@x.T+RIDGE*eye,y.double())).T.float()


def previous(seed):
    text=sum((balance.practice(seed,j)[0] for j in range(8)),[])
    for practice in (lines.practice,waves.practice):
        text.extend(r[0] for j in range(8) for r in practice(seed,j))
    assert len(text)==1536 and not set(text)&set(world.PRACTICE)
    return text


@torch.no_grad()
def fit(a):
    t=time.perf_counter()
    src=ck.source()
    old,d=assembly.load(a.checkpoint,"cpu")
    seed=old.core.seed
    assert type(old) is Tight
    info=json.loads((ck.locate(a.checkpoint).parent/"scale.json").read_bytes())
    assert info["sha256"]==fp(a.checkpoint) and info["verified"]
    for name in ("core","contract","tight_wave","draft","refocus","wave_field","wave_school",
                 "paper_window","word_world","fit_draft","fit_affirm","colour","word_contact"):
        assert src[name+".py"]==d["sources"][name+".py"],name
    model=Hue(seed).eval()
    loaded=model.load_state_dict(old.state_dict(),strict=False)
    assert set(loaded.missing_keys)=={"pigment.weight","subject.weight"} and not loaded.unexpected_keys
    model.core.refresh()
    first,last,command=world.training(seed)
    n=len(first)
    total=2*TOTAL+env.FRAMES
    assert total%8==0
    cfg=io.Config(seed=seed,batch=n,ticks=total//8,stage="rehearse_hue",horizon=250,device="cpu")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    origin=world.TRAIN+seed
    ck.record(folder/"settings.json",dict(seed=seed,device="cpu",checkpoint=a.checkpoint,origin=origin,
        digest=fp(a.checkpoint),at=now(),sources=src,config=asdict(cfg),os_input=False,usd=0,solves=2,
        updates=0,links=6144,word_features=511,ridge=RIDGE,per_stream=total))
    pad=w.Pad("cpu")
    loop=state=None
    samples=[]
    target=[]
    turns=[]
    for j,(query,expected) in enumerate(world.lesson(first,last)):
        screen=pad.image(query,origin+j*1009)
        if loop is None:
            loop=w.Loop(old,pad,screen)
        start=w.initial(old,screen,state)
        state,tape=loop.run(screen,start,TOTAL)
        rows=rr.analyse(pad,tape,query,expected)
        score={k:sum(r[k] for r in rows) for k in ("complete","seen","typed","wrong","button","motion","stuck")}
        ck.log(folder/"history.jsonl",dict(turn=j,totals=score,rows=rows))
        turns.append(score)
        samples.append(state.live.charges.links.flatten(1)-.5)
        target.extend(world.value(c) for c in (first,last)[j])
        print(j,score,flush=True)
    before=state
    _,state,page,x,read=drawscan(old,pad,[(q,) for q in command],origin+2018,state,loop)
    memory=torch.cat(samples)
    desired=torch.tensor(target,dtype=torch.float32)[:,None]
    old_x=project(model,pad,previous(seed))
    phrases=contacts(torch.cat((x,old_x)))
    member=torch.zeros(len(phrases),1)
    member[:n]=1.
    model.pigment.weight.copy_(minimum(memory,desired))
    model.subject.weight.copy_(solve(phrases,member))
    pred=model.pigment(memory)
    values=model.subject(phrases)
    after,_,_=model.bias(state.live)
    assert torch.allclose(pred[n:],after,atol=2.e-5)
    fit_result=dict(total=len(pred),correct=int(((pred-desired).abs()<.5).sum()),
        max_error=float((pred-desired).abs().max()),rms=float((pred-desired).square().mean().sqrt()),
        member_min=float(values[:n].min()),former_max=float(values[n:].max()),
        former_triggered=int((values[n:]>.6).sum()),former=len(old_x))
    ck.record(folder/"examples.json",dict(initial=first,corrected=last,command=command,target=target,
                estimated=pred[:,0].tolist(),request=values[:n,0].tolist(),reading=read))
    for k,v in old.state_dict().items():
        assert torch.equal(v,model.state_dict()[k]),k
    _,final,screen,new,again=drawscan(model,pad,[(q,) for q in command],origin+2018,before)
    assert torch.equal(new,x) and torch.equal(final.live.charges.links,state.live.charges.links)
    assert ck.position(cfg,d["step"])==total
    # u000250 is an inherited rehearsal boundary, not 250 optimiser updates.
    data=dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=model.state_dict(),optimizer={},scheduler={},
        stream_position=total,position_schema=2,ctx=final._asdict(),scene=screen._asdict(),sources=src,
        random=ck.rng("cpu"),traces=dict(parent=a.checkpoint,digest=fp(a.checkpoint),updates=0,solves=2))
    pt=write(folder,"u000250",data)
    net,item=assembly.load(pt,"cpu")
    for key in ("model","ctx","scene","random"):
        assert ck.differences(item[key],data[key])==0.
    assert ck.differences(net.state_dict(),model.state_dict())==0.
    stats=dict(seed=seed,checkpoint=pt,sha256=fp(pt),parent=a.checkpoint,verified=True,turns=turns,
        n=n,per_stream=total,coefficients=6655,solves=2,updates=0,seconds=time.perf_counter()-t,usd=0,
        reading=again,training=fit_result,dimensions=model.dimensions(model.initial(1)))
    ck.record(folder/"pigment.json",stats)
    print(pt,fit_result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    fit(cli.parse_args())
