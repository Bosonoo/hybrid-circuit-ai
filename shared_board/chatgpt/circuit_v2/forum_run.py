"""Frozen FORUM rollouts. Only retinal and recurrent signals enter tick()."""
import argparse
from pathlib import Path
import copy
import io
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from forum_world import scene,TESTS,PANELS,POSITIVE,CONTROL,DONORS,Display,d
from forum_train import KINDS,load_all,signature,school,raw_weights,receipt,store,digest,PARENTS
from forum_cell import tick,initial
from truepoint_run import Lens
from compass_run import choose,save,trace_key

BASE="old"
MAIN=(BASE,*KINDS)
PROBES=("sham","zero","swap","intention")
CROSS=("foreign","foreign_intention")


def menu():
    for deck in TESTS:
        for method in MAIN:
            yield deck,method,"normal"
            if deck in POSITIVE:
                yield deck,method,"side"
            if method!=BASE and deck in CONTROL:
                for probe in PROBES:
                    yield deck,method,probe
                if deck in DONORS:
                    for probe in CROSS:
                        yield deck,method,probe


def directory(root,arm,i):
    return root/("v2forum"+arm+str(i))


def plan(cfg,fits):
    return dict(parent=signature(cfg),models=fits,code=receipt("forum_run"),menu=[list(v) for v in menu()])


def identical(a,b):
    if a is None:
        return b is None
    if torch.is_tensor(a):
        return torch.equal(a,b)
    return len(a)==len(b) and all(identical(v,w) for v,w in zip(a,b))


def alternative(state,kind,donor):
    v,f,s,q=state
    if kind=="zero":
        s=torch.zeros_like(s)
    elif kind=="sham":
        s=s[torch.arange(len(s))]
    elif kind in ("swap","foreign"):
        source=s if kind=="swap" else donor["slow"]
        assert source.shape==s.shape
        s=source[torch.arange(len(s))^1]
    elif kind in ("intention","foreign_intention"):
        assert q.count_nonzero()==0 and donor["intent"].shape==q.shape
        q=donor["intent"][torch.arange(len(q))^1]
    else:
        assert kind in ("normal","side")
    return v,f,s,q


def verify(core,w,net,motor,frame,state,result,old):
    buffer=io.BytesIO()
    torch.save(state,buffer)
    buffer.seek(0)
    restored=torch.load(buffer,map_location="cpu",weights_only=True)
    repeated=tick(core,w,net,motor,frame,restored,old)
    assert identical(result,repeated)


@torch.inference_mode()
def trial(world,core,net,hand,method,probe,donor=None):
    cam=Display(world)
    state=initial(core,net,cam.n)
    matrix=core.matrix()
    motor=Lens(hand,"side" if probe=="side" else "original")
    assert raw_weights(motor)==raw_weights(hand)
    commands=[]
    labels=[]
    place=[]
    current=[]
    authority=[]
    checks=0
    before=state
    old=method==BASE
    while cam.t<cam.length:
        if cam.t==cam.horizon:
            before=state
            state=alternative(state,probe,donor)
        frame=cam.frame()
        result=tick(core,matrix,net,motor,frame,state,old)
        if cam.t in (0,cam.horizon,cam.horizon+7):
            duplicate=copy.deepcopy(cam)
            for k,n in (("side",1),("answer",5),("legend",5),("asked",1)):
                duplicate.data[k]=n-duplicate.data[k]
            duplicate.data["permit"]=~duplicate.data["permit"]
            assert np.array_equal(frame,duplicate.frame())
            verify(core,matrix,net,motor,duplicate.frame(),state,result,old)
            checks+=1
        move,state,z,answer=result
        if z is not None:
            place.append(choose(z[3]).numpy().astype(np.int8))
            current.append(state[-1].numpy())
            authority.append(z[4].numpy())
        commands.append(move.numpy())
        labels.append(answer.argmax(1).numpy().astype(np.int8))
        cam.apply(commands[-1])
    if not current:
        before=state
    assert checks==(3 if current else 1)
    signals=dict(commands=np.stack(commands),answer=np.stack(labels),place=np.asarray(place,dtype=np.int8),
          current=np.asarray(current,dtype=np.float32),authority=np.asarray(authority,dtype=np.float32))
    trace=dict(**signals,volts=before[0].numpy(),fast=before[1].numpy(),slow=before[2].numpy())
    return trace,trace_key(signals),checks


def name_of(deck,method,variant):
    return "__".join((deck,method,variant))


def patches(path,deck,method,probe):
    if probe not in ("intention",*CROSS):
        return None
    src=DONORS[deck] if probe in CROSS else deck
    file=path/(name_of(src,method,"normal")+".npz")
    meta=school.load(file.with_suffix(".json"))
    assert meta["trace"]==digest(file)
    with np.load(file,allow_pickle=False) as z:
        return dict(intent=torch.from_numpy(z["current"][0]),slow=torch.from_numpy(z["slow"]))


def run(root,arm,seed):
    core,hand,nets,cfg=load_all(root,arm,seed)
    path=directory(root,arm,seed)
    path.mkdir(exist_ok=True)
    settings=plan(cfg,{k:raw_weights(net) for k,net in nets.items()})
    ref=path/"settings.json"
    if not ref.exists():
        store(ref,settings)
    assert school.load(ref)==settings
    tickets={}
    start=time.monotonic()
    for deck,method,probe in menu():
        name=name_of(deck,method,probe)
        dest=path/(name+".json")
        tape=dest.with_suffix(".npz")
        if not dest.exists():
            data=scene(deck)
            assert d.proof(data)==cfg["scenes"][deck]
            net=nets[method] if method in KINDS else nets["local"]
            donor=patches(path,deck,method,probe)
            t=time.monotonic()
            trace,key,checks=trial(data,core,net,hand,method,probe,donor)
            if method==BASE and probe=="normal" and deck in PANELS:
                origin=root/("v2compass"+arm+str(seed))/(deck+"_held_normal.json")
                assert key==school.load(origin)["key"]
            full=trace_key(trace)
            if probe=="sham":
                earlier=path/(name_of(deck,method,"normal")+".json")
                assert full==school.load(earlier)["key"]
            save(tape,trace)
            store(dest,dict(deck=deck,method=method,probe=probe,code=signature(settings),
                    trace=digest(tape),key=full,commands=key,restart=checks,seconds=time.monotonic()-t))
        meta=school.load(dest)
        assert meta["trace"]==digest(tape) and meta["code"]==signature(settings)
        tickets[name]=digest(dest)
        if len(tickets)%20==0:
            print(arm,seed,len(tickets),round(time.monotonic()-start,2),flush=True)
    assert raw_weights(hand)==cfg["hand"] and school.old.compare(core)==cfg["body"]
    if not (path/"complete.json").exists():
        store(path/"complete.json",tickets)
    assert school.load(path/"complete.json")==tickets
    print("finished",arm,seed,len(tickets),round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
