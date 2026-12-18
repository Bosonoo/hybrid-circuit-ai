"""Three independent impressions. Only the physical key feedback can write."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
from checked_card import CheckedCard
import echo_world as echo
from fit_mature import parent_check
from interleave import transform
from join_union import neutral
import keyworld
import ktask
import optical_links
from paper_window import Pad
from quorum import Quorum,Pedestal,Loaded
import quorum_world as w
import relay_test as r
from repeat_light import take
from runtime import tensors
from trainer import now
from visit_full import read,write,fp
from voice_test import data


def targets():
    used={a for o in ktask.ORIGINS for a in ktask.subjects(o)}
    exclude=used|set(keyworld.case_strings(r.NEW,100,practice=True,exclude=used))
    result=keyworld.case_strings(w.TEST,100,practice=True,exclude=exclude)
    assert len(set(result))==100 and not exclude&set(result)
    return result


def untensor(template,flat):
    it=iter(flat)
    def replace(v):
        t=next(it)
        assert t.shape==v.shape and t.dtype==v.dtype and t.device==v.device
        return t
    obj=transform(template,replace)
    assert next(it,None) is None
    return obj


def first_ten(net,pad,task,prev):
    # Ordinary eager ticks for the ten-step audit. Preserve all previous
    # hand and circuit charges. The simulator starts a new classroom page.
    stage=echo.Bench.__new__(echo.Bench)
    stage.net=net
    stage.pad=pad
    stage.marker=optical_links.bezel(pad.device)
    stage.task=w.study.sheets(task)[0]
    stage.state=io.detach(echo.start(net,task,prev),True)
    results=[]
    for _ in range(10):
        feedback=stage.step()
        results.append(dict(event=feedback,levels=stage.state.body.keys.clone(),
                  buttons=stage.state.body.buttons.clone(),state=list(tensors(io.detach(stage.state,True)))))
    return results


def bookmark(folder,net,pad,before,task):
    steps=first_ten(net,pad,task,before)
    pt=write(folder,"transfer",dict(tensors=list(tensors(before)),steps=steps))
    ck.record(folder/"bookmark.json",dict(item=pt,sha=fp(pt),n=len(before.clock),ticks=10))


def examine(net,pad,folder,tag,world,exact=False):
    begin=time.perf_counter()
    facts=[]
    states={}
    before=None
    bench=None
    for j in range(3):
        task=w.curriculum(pad,j)
        if bench is None:
            bench=echo.Bench(net,pad,w.study.sheets(task)[0])
        if j==2 and tag=="repeat":
            bookmark(folder,net,pad,before,task)
        after,trace=w.teach(bench,task,before)
        for key in w.ARMS:
            facts.append(w.assess(net,pad,j,key,task,before,after,trace,exact))
            states[key,j+1]=take(after,w.selection(key))
        before=after
        print(tag,j+1,"typed",sum(x["typed"] for x in facts if x["round"]==j+1),flush=True)
    before=states["clean",2]
    bench=None
    for j,origin in enumerate(w.EXTEND):
        task=w.study.content(pad,origin,3,"learn",w.N)
        if bench is None:
            bench=echo.Bench(net,pad,w.study.sheets(task)[0])
        after,trace=w.teach(bench,task,before)
        facts.append(w.assess(net,pad,j+2,"established",task,before,after,trace,exact))
        states["established",j+3]=after
        before=after
    ck.record(folder/(tag+"_practice.json"),dict(rows=facts,seconds=time.perf_counter()-begin))
    deck=keyworld.Deck(pad.device)
    assert torch.equal(deck.atlas,pad.atlas[:6]) and torch.equal(deck.layout,pad.layout)
    loop=None
    totals={}
    for key,k,face in w.checks():
        prior=states[key,k]
        outcome,loop=r.challenge(net,deck,prior,world,w.TEST,face,"standard",loop)
        ck.record(folder/f"{tag}_{key}_{k}.json",dict(**outcome,model=tag,lesson=key,round=k))
        stats=outcome["summary"]
        totals[key,k]=stats
        print(tag,key,k,stats["complete"],stats["raw_errors"],stats["mistyped"],stats["stuck"],flush=True)
    return {(x["arm"],x["round"]):x for x in facts},totals


def marks(practice,candidate,old):
    def good(x):
        return min(x["complete"],x["strict"])>=98 and x["safe"]==100 and not x["raw_errors"]
    def safe(x):
        return x["safe"]==100 and not (x["raw_errors"] or x["mistyped"] or x["moved"])
    ok=[]
    for key in w.MAIN:
        ok.append(good(candidate[key,3]) and practice[key,3]["courier"]==380)
    last=("late_pair","late_lower")
    win=min(candidate[a,3]["complete"] for a in last)-min(old[a,3]["complete"] for a in last)
    return dict(physical=all(v["physical"] for v in practice.values()),
        cold=all(q["blank"]==380 for (arm,k),q in practice.items() if k==1),
        unsupported=all(safe(candidate[k,i]) for k,i in
                     (("clean",1),("early_pair",1),("early_pair",2),("interrupted",2))),
        one_bad=all(ok),gain=win>=20,
        stale=(practice["interrupted",2]["changed"]==0 and practice["interrupted",3]["courier"]==380
               and good(candidate["interrupted",3])),
        replace=(practice["replacement",2]["blank"]==380 and practice["replacement",3]["third"]==380
                 and safe(candidate["replacement",2]) and good(candidate["replacement",3])),
        keep_prior=(practice["established",3]["changed"]==0 and
                    practice["established",3]["courier"]==380 and good(candidate["established",3])),
        commit_new=practice["established",4]["third"]==380 and good(candidate["established",4]))


def replay(a,folder,pad,net,source,world):
    original=ck.private(a.previous)
    m=data(original,"quorum")
    snapshot=data(original,"bookmark")
    assert m["sha256"]==source["sha256"] and m["checkpoint"]==a.checkpoint
    assert snapshot["sha"]==fp(snapshot["item"])
    saved=read(snapshot["item"],a.device)
    task=w.curriculum(pad,2)
    shape=echo.start(net,task)
    before=untensor(shape,saved["tensors"])
    assert len(before.clock)==snapshot["n"]
    again=first_ten(net,pad,task,before)
    exact=all(torch.equal(a[k],b[k]) for a,b in zip(saved["steps"],again,strict=True)
              for k in ("event","levels","buttons"))
    delta=ck.differences(saved["steps"],again)
    assert len(again)==snapshot["ticks"]==10
    # Follow the restored numerical state through all 95 real effects.
    bench=echo.Bench(net,pad,w.study.sheets(task)[0])
    after,trace=w.teach(bench,task,before)
    case="early_pair"
    truth=next(z for z in data(original,"repeat_practice")["rows"] if z["arm"]==case and z["round"]==3)
    teacher=w.assess(net,pad,2,case,task,before,after,trace,a.pedestal)
    result,_=r.challenge(net,keyworld.Deck(a.device),take(after,w.selection(case)),world,w.TEST,2,"standard",None)
    held=data(original,"repeat_early_pair_3")
    same=all(result[k]==held[k] for k in ("subject_hash","images","trace","summary","rows","gap"))
    passed=exact and delta<=1.e-6 and teacher==truth and same
    row=dict(previous=a.previous,checkpoint=a.checkpoint,seed=source["seed"],sha256=source["sha256"],
             delta=delta,events=exact,ticks=10,practice=teacher==truth,exam=same,n=100,passed=passed,
             device=a.device,usd=0.,os_input=False,bookmark=snapshot["sha"])
    ck.record(folder/"replay.json",row)
    print("resume",row,flush=True)
    assert passed


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    start=time.perf_counter()
    world=targets()
    pad=w.classroom(Pad(a.device))
    folder=ck.private(a.name)
    kind=Pedestal if a.pedestal else Quorum
    if a.previous:
        src=parent_check(a.checkpoint,"quorum.json")
        net,_=assembly.load(a.checkpoint,a.device)
        assert type(net) is kind and src["device"]==a.device
        folder.mkdir(exist_ok=False)
        return replay(a,folder,pad,net,src,world)
    source=parent_check(a.checkpoint,"checkedcard.json")
    parent,d=assembly.load(a.checkpoint,a.device)
    seed=parent.core.seed
    assert type(parent) is CheckedCard and seed==source["seed"] and source["device"]==a.device
    assert d["config"]["stage"]==source["stage"]=="rehearse_checkedcard"
    folder.mkdir(exist_ok=False)
    src=ck.source()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_pedestal" if a.pedestal else "rehearse_quorum")
    meta=dict(checkpoint_parent=a.checkpoint,source=source["sha256"],seed=seed,stage=cfg.stage,
        lessons=w.ROUNDS,extra=w.EXTEND,order=w.ARMS,n=w.N,exam=w.TEST,
        device=a.device,steps=0,usd=0.,os_input=False)
    ck.record(folder/"settings.json",dict(**meta,config=asdict(cfg),sources=src,at=now()))
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,assembly=meta))
    net,u=assembly.load(pt,a.device)
    assert type(net) is kind and all(torch.equal(u["model"][k],z) for k,z in d["model"].items())
    dims=net.dimensions(net.initial(1))
    assert dims["additions"]==source["dimensions"]["additions"]
    assert dims["state"]==dict(source["dimensions"]["state"],witness=1520)
    st=parent.initial(2)
    obs=io.Observation(*(t.to(a.device) for t in neutral(st)))
    a1,b1,c1=net.tick(obs,net.initial(2))
    gap=ck.differences((a1,Loaded(*b1[:-1]),c1),parent.tick(obs,st))
    assert gap==0 and not b1.witness.any()
    original,baseline=examine(parent,pad,folder,"last",world,a.pedestal)
    cards,summary=examine(net,pad,folder,"repeat",world,a.pedestal)
    assert all(original[k]["order"]==v["order"] and original[k]["gain"]==v["gain"]
               for k,v in cards.items())
    result=marks(cards,summary,baseline)
    ck.record(folder/"quorum.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,dimensions=dims,
                 gap=gap,criteria=result,screen=all(result.values()),elapsed=time.perf_counter()-start))
    print(seed,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--previous")
    p.add_argument("--pedestal",action="store_true")
    run(p.parse_args())
