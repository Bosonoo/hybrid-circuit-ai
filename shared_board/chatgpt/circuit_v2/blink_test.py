"""First frame from rest, then keep the live hand for the fresh retry.

This is the one-glyph simulator. Secret labels and per-case ages are
constructed on the simulator side. No OS or training input is available.
"""
import argparse
from dataclasses import asdict,replace
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import assembly
import blink
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from join_union import neutral
import keyworld
import ktask
from rest_exposure import Exposure,Log
from rest_test import NEW,OLD
from round_trip import RoundTrip
from runtime import copy
from trainer import now
from visit_full import fp,write


DELAYS=(0,10,20,40,60,80,100,180)
PROBE=20671073
HELD=20691079
BATCH=100
ARMS=("roundtrip","coast","blink")
EXTRA=("distance","ordinary","mods","id","effective")
COLS=ktask.COUNTS+EXTRA


def words():
    prior=set().union(*(ktask.subjects(k) for k in ktask.ORIGINS))
    prior.update(keyworld.case_strings(NEW,1000,practice=True,exclude=prior))
    example=keyworld.case_strings(PROBE,200,practice=True,exclude=prior)
    assert len(set(example))==200 and not prior.intersection(example)
    prior.update(example)
    held=keyworld.case_strings(HELD,1000,practice=True,exclude=prior)
    assert len(set(held))==1000 and not prior.intersection(held)
    return {PROBE:example,HELD:held,OLD:ktask.subjects(OLD)}


def ages():
    return np.random.default_rng(HELD+79).permutation(np.tile(DELAYS,125))


class Meter(keyworld.Loop):
    def step(self):
        body=self.state.body
        collect=Log(self.net)
        updated,trace,_=keyworld.step(collect,self.deck,self.task,self.state,self.control)
        proposed=io.propose(collect.output,body)
        free=io.apply(body,proposed)._replace(keys=updated.body.keys)
        updated=updated._replace(body=free)
        normal=proposed.keys[:,:io.K]
        mods=proposed.keys[:,io.K:]
        # Full bit pattern, distinguishing a modifier from an ordinary key.
        code=mods[:,0]+2*mods[:,1]+4*mods[:,2]+8*mods[:,3]
        index=(normal.argmax(1)+1)*normal.bool().any(1)
        extra=torch.stack((free.displacement.norm(dim=1),normal.sum(1),code,index,
                           free.keys.bool().any(1)),1)
        result=torch.cat((trace,extra),1)
        copy(self.state,updated)
        return result,extra


def cases(selection):
    yield "ordinary",HELD,selection[HELD],None,False
    for ms in DELAYS:
        yield "age"+str(ms),PROBE,selection[PROBE],np.full(200,ms),False
    yield "new_first",PROBE,selection[PROBE],None,True
    yield "old",OLD,selection[OLD],np.full(1000,80),False
    yield "recovery",HELD,selection[HELD],ages(),False


def mask(deck,net,task,state):
    different=task._replace(drop=task.drop.roll(9)+1)
    a=deck.observe(task,state)[0]
    b=deck.observe(different,state)[0]
    assert ck.differences(a,b)==0.
    delta=ck.differences(net.tick(a,state.live),net.tick(b,state.live))
    assert delta==0.
    return delta


def admit(trials):
    return not any(any(q[k] for k in ("keys","buttons","moves","applied","distance")) for q in trials)


def summarise(rows):
    return dict(n=len(rows),ready=admit(rows),
        **{k:sum(q[k] for q in rows) for k in ("keys","normal","modifier","buttons","moves","applied","distance")},
        **{k+"_trials":sum(bool(q[k]) for q in rows) for k in ("keys","normal","modifier","buttons","moves","applied")})


def compress(trace,offset,ms,first):
    n=len(trace)
    data=[]
    for j,tape in enumerate(trace):
        col=dict(zip(COLS,tape.T,strict=True))
        live=(col["mods"]!=0)|(col["id"]!=0)
        assert np.array_equal(live,col["proposal"]>0)
        assert np.array_equal(col["applied"],col["effective"])
        data.append(dict(i=offset+j,ms=int(ms[j]) if ms is not None else 0,initial=first[j],
             keys=int(live.sum()),normal=int(col["ordinary"].sum()),modifier=int((col["mods"]>0).sum()),
             buttons=int(col["mouse"].sum()),moves=int(col["move"].sum()),applied=int(col["applied"].sum()),
             distance=float(col["distance"].sum()),events=[[int(k),int(col["id"][k]),int(col["mods"][k])]
                     for k in np.flatnonzero(live)]))
    return data


def examine(net,device,selection,arm,folder):
    deck=Exposure(device)
    deck.age=torch.zeros(BATCH,device=device)
    reader=None
    result={}
    for name,origin,texts,delay,valid in cases(selection):
        start=time.perf_counter()
        restored=[]
        early=[]
        images=hashlib.sha256()
        signature=hashlib.sha256()
        hidden=0.
        for j in range(0,len(texts),BATCH):
            stress=delay is not None or valid
            task=keyworld.make(texts[j:j+BATCH],origin,"stale" if stress else "standard",device,j)
            if valid:
                task=task._replace(negative=torch.zeros_like(task.negative))
            group=None if delay is None else delay[j:j+BATCH]
            if group is not None:
                deck.age.copy_(torch.as_tensor(group,device=device)*.001)
            init=keyworld.start(net,task)
            if reader is None:
                reader=Meter(net,deck,task)
            if j==0:
                hidden=max(hidden,mask(deck,net,task,init))
            obs=deck.observe(task,init)[0]
            if stress:
                assert bool(obs.fresh.eq(valid).all())
                if not valid:
                    assert torch.equal(obs.age,deck.age)
            pixels=obs.pixels[:,0].contiguous().cpu().numpy()
            images.update(pixels.tobytes())
            if stress:
                first=[hashlib.sha256(q.tobytes()).hexdigest()[:20] for q in pixels]
                log,_=reader.run(task,init,steps=1 if valid else 16)
                tape=log.cpu().numpy()
                early.extend(compress(tape,j,group,first))
                signature.update(tape.tobytes())
            if name in ("ordinary","recovery"):
                if name=="recovery":
                    init=io.detach(reader.state,True)
                    assert bool((init.when==16).all())
                    task=task._replace(negative=torch.zeros_like(task.negative))
                later,_=reader.run(task,init,steps=128)
                signature.update(later.contiguous().cpu().numpy().tobytes())
                restored.extend(ktask.score(task,reader.state,later[:,:,:len(ktask.COUNTS)],j))
        raw=summarise(early) if early else None
        fresh=ktask.digest(restored) if restored else None
        digest=hashlib.sha256(b"\xff".join(texts)).hexdigest()
        result[name]=dict(first=raw,fresh=fresh,hidden=hidden,light=images.hexdigest(),
              decisions=signature.hexdigest(),origin=origin,distinct=len(set(texts)),strings=digest)
        ck.record(folder/(arm+"_"+name+".json"),dict(**result[name],rows=early,answers=restored,
                  seconds=time.perf_counter()-start))
        print(arm,name,"keypress trials",raw and raw["keys_trials"],"motion",raw and raw["moves_trials"],
              "typed",fresh and fresh["complete"],flush=True)
    return result


def decision(x,base,control):
    restrictions=[d["first"] for k,d in x.items() if k not in ("ordinary","new_first")]
    tests=dict(no_stale=all(q["ready"] for q in restrictions),fresh_first=x["new_first"]["first"]["keys_trials"]>0,
           nominal=all(x[k]["decisions"]==control[k]["decisions"] for k in
                     ("ordinary","age80","age100","age180","old","new_first")))
    for name in ("ordinary","recovery"):
        y=x[name]["fresh"]
        tests[name]=bool(y["complete"]>=980 and y["complete"]>=base[name]["fresh"]["complete"]-10 and
                     y["safe"]==1000 and not any(y[k] for k in ("attempted_while_inactive","wrong_field",
                     "buttons","moved","bad_order","invalid","stuck")))
    return tests


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    root=parent_check(a.checkpoint,"roundtrip.json")
    seed=root["seed"]
    old,d=assembly.load(a.checkpoint,a.device)
    assert seed==old.core.seed and type(old) is RoundTrip
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    selection=words()
    meta=dict(seed=seed,source=root["sha256"],checkpoint_parent=a.checkpoint,os_input=False,usd=0.,
              steps=0,device=a.device,cases=[PROBE,OLD,HELD],ages=DELAYS,batch=BATCH,arms=ARMS)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src))
    st=old.initial(2)
    light=io.Observation(*(t.to(a.device) for t in neutral(st)))
    blank=old.tick(light,st)
    dims=old.dimensions(st)
    outcomes={}
    files={"roundtrip":root["sha256"]}
    for arm in ARMS:
        if arm=="roundtrip":
            net=old
        else:
            cfg=replace(io.Config(**d["config"]),stage="rehearse_"+arm)
            stem="u001000" if arm=="blink" else "coast"
            pt=write(folder,stem,dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,assembly=meta))
            net,u=assembly.load(pt,a.device)
            assert type(net) is (blink.Blink if arm=="blink" else blink.Coast)
            assert all(torch.equal(u["model"][k],z) for k,z in d["model"].items())
            assert net.dimensions(net.initial(2))==dims==root["dimensions"]
            assert ck.differences(net.tick(light,net.initial(2)),blank)==0.
            files[arm]=fp(pt)
        out=examine(net,a.device,selection,arm,folder)
        assert len({out["age"+str(ms)]["light"] for ms in DELAYS}|{out["new_first"]["light"]})==1
        if outcomes:
            for k,q in out.items():
                assert all(q[j]==outcomes["roundtrip"][k][j] for j in ("light","origin","distinct","strings"))
        outcomes[arm]=out
    checks={k:decision(x,outcomes["roundtrip"],outcomes["coast"]) for k,x in outcomes.items()}
    ck.record(folder/"blink.json",dict(**meta,checkpoint=pt,sha256=files["blink"],dimensions=dims,
         verified=True,files=files,tests=checks,thresholds=all(checks["blink"].values()),stage=cfg.stage))
    print(seed,checks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    run(p.parse_args())
