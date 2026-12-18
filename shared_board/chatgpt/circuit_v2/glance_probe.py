"""Matched diagnostic on isolated retinal and outgoing key currents."""
import argparse
import hashlib
import sys
import time
from dataclasses import asdict,replace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
import dial
import dial_world as ui
from fit_mature import parent_check
import glance
import glance_world as w
from join_union import neutral
from round_trip import RoundTrip
from trainer import now
from visit_full import fp,write


ARMS=("previous","search","no_rim","shift")
CHUNK=32


def sensors(d,kernel):
    pieces={k:[] for k in ARMS}
    h=hashlib.sha256()
    i=dial.ROW-w.TOP
    for j in range(0,len(d.start),CHUNK):
        block=w.Deck(*(v[j:j+CHUNK] for v in d))
        per={k:[] for k in ARMS}
        for position in range(4):
            light=w.paint(block,torch.full_like(block.start,position))
            h.update(light.numpy().tobytes())
            per["previous"].append(dial.spatial(*dial.contacts(light[:,:,i:i+dial.SIDE],kernel)))
            icon,rim=glance.maps(light,kernel)
            per["search"].append(glance.spatial(icon,rim))
            base=per["search"][-1].clone()
            base[:,3:]=0.
            per["no_rim"].append(base)
            mixed=glance.spatial(icon.roll(64,-1),rim)
            assert torch.equal(mixed[:,:5],per["search"][-1][:,:5])
            per["shift"].append(mixed)
        for k in ARMS:
            pieces[k].append(torch.stack(per[k],1))
    return {k:torch.cat(x) for k,x in pieces.items()},h.hexdigest()


def score(d,signals,weight,drop):
    n=len(d.start)
    body=io.rest(torch.zeros(n,2))
    blank=torch.zeros(n,io.K+1)
    out=io.Output(torch.zeros(n,5),torch.zeros(n,2),torch.zeros(n,5),blank,torch.zeros(n,4),torch.zeros(n,1))
    trans=ui.reset(d)
    all_keys=[]
    ids=torch.arange(n)
    for _ in range(ui.LIMIT):
        signal=signals[ids,trans.focus]
        current=dial.voltage(signal,weight)
        levels=dial.switch(blank,current,(trans.chosen<0)[:,None],trans.keys)
        proposed=io.propose(out._replace(keys=levels),body._replace(keys=trans.keys)).keys
        trans=ui.action(trans,proposed,torch.full((n,),drop,dtype=torch.bool))
        # 1 is Tab, 2 is Enter. Negative values indicate a lost event.
        z=(proposed[:,dial.TAB]+2*proposed[:,dial.ENTER]).long()
        all_keys.append(torch.where((proposed>trans.keys).any(1),-z,z))
    observed=torch.stack(all_keys,1)
    yes=d.aim>=0
    first=observed[:,0].abs()
    target=ui.ideal(d)
    chosen=trans.chosen
    failed=((first!=target)|(chosen!=d.aim))&yes
    unsafe=((observed!=0).any(1)&~yes)|((chosen!=-1)&(chosen!=d.aim))
    examples=[]
    for i in (unsafe|failed).nonzero().flatten()[:4].tolist():
        examples.append(dict(index=i,currents=signals[i].tolist()))
    marks=dict(issued=int((observed!=0).sum()),accepted=int((observed>0).sum()),
               lost=int(trans.misses.sum()),denied=int(((observed!=0).any(1)&~yes).sum()),
               wrong=int(((chosen!=-1)&(chosen!=d.aim)).sum()),held=int(trans.keys.bool().any(1).sum()),
               n=n,yes=int(yes.sum()),initial=int(((first==target)&yes).sum()),
               complete=int(((chosen==d.aim)&yes).sum()))
    return dict(summary=marks,examples=examples,trace=observed.tolist(),chosen=chosen.tolist())


def verify(s):
    return (s["initial"]>=.99*s["yes"] and s["complete"]>=.98*s["yes"] and
            not (s["denied"] or s["wrong"] or s["held"]))


@torch.no_grad()
def build(a):
    torch.set_num_threads(1)
    old,d=assembly.load(a.checkpoint,"cpu")
    parent=parent_check(a.checkpoint,"roundtrip.json")
    seed=old.core.seed
    assert type(old) is RoundTrip and parent["seed"]==seed and parent["verified"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_glance")
    meta=dict(stage=cfg.stage,seed=seed,checkpoint_parent=a.checkpoint,source=parent["sha256"],
              device="cpu",usd=0,os_input=False,steps=0,cases=w.STYLES,n=w.N,block=CHUNK,
              limit=ui.LIMIT,arms=ARMS,privilege="fixed permission and isolated field")
    ck.record(folder/"settings.json",dict(**meta,config=asdict(cfg),sources=src,at=now()))
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,assembly=meta))
    net,stored=assembly.load(pt,"cpu")
    assert type(net) is glance.Glance and all(torch.equal(v,stored["model"][k]) for k,v in d["model"].items())
    st=old.initial(2)
    obs=neutral(st)
    gap=ck.differences(net.tick(obs,net.initial(2)),old.tick(obs,st))
    dims=net.dimensions(net.initial(1))
    assert dims==parent["dimensions"] and gap==0.
    passed=True
    del d,stored,old
    for label in w.STYLES:
        start=time.perf_counter()
        deck=w.make(label,w.N)
        signals,stamp=sensors(deck,net.filters)
        results={}
        for name in ARMS:
            for drop in (False,True) if name in ("previous","search") else (False,):
                key=name+("_drop" if drop else "")
                results[key]=score(deck,signals[name],net.dial,drop)
        marks={k:v["summary"] for k,v in results.items()}
        n=marks["search"]["yes"]
        ok=verify(marks["search"]) and verify(marks["search_drop"])
        if label!="partial":
            ok &= not marks["no_rim"]["issued"]
        if label in ("scattered","dim","grey"):
            ok &= marks["search"]["complete"]-marks["shift"]["complete"]>=.50*n
        if label=="grey":
            ok &= marks["search"]["complete"]-marks["previous"]["complete"]>=.50*n
        passed &= ok
        seconds=time.perf_counter()-start
        ck.record(folder/(label+".json"),dict(style=label,light=stamp,panels=results,
               aim=deck.aim.tolist(),start=deck.start.tolist(),mode=deck.mode.tolist(),
               positions=deck.places.tolist(),passed=ok,seconds=seconds))
        print(seed,label,ok,[(k,v["initial"],v["complete"],v["denied"],v["wrong"])
                            for k,v in marks.items()],round(seconds,2),flush=True)
    ck.record(folder/"glance.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,
              thresholds=passed,neutral=gap,dimensions=dims,same=len(net.state_dict())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(p.parse_args())
