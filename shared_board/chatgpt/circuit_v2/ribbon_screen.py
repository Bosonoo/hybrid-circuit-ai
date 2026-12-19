"""RIBBON closed loop. Neither a direct reply nor a target enters action selection."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ribbon_cell import Ribbon
from ribbon_world import Editor
from ribbon_cases import SECTIONS,FAMILIES,questions,grade,stamp,scene,limit
from keyway_world import atlas
from keyway_run import source
from galley_run import replay,state_distance
from book_train import store,atomic


def equivalent(proposed,other):
    x,s=proposed
    y,t=other
    assert np.array_equal(x,y) and state_distance(s.language,t.language)==0
    assert all(np.array_equal(i,j) for i,j in zip(s.memory,t.memory,strict=True))
    assert (s.fault,s.opening,s.pending,s.row)==(t.fault,t.opening,t.pending,t.row)
    assert torch.equal(s.rng,t.rng)


def challenge(net,s,world,frame):
    clone,copy=replay((s,world))
    assert np.array_equal(copy.frame(),frame)
    equivalent(net.act(frame,s),net.act(copy.frame(),clone))
    for _ in range(10):
        v,clone=net.act(copy.frame(),clone)
        copy.step(v)
    blank=replay(world)
    blank.withdrawn=blank.changed=True
    for _ in range(8):
        v,s=net.act(blank.frame(),s)
        assert not v.any()
        blank.step(v)
        assert not blank.down and not blank.send
    assert blank.text==world.text and blank.applied==world.applied
    return clone,copy


@torch.inference_mode()
def write(net,state,world,cap,tag,pieces=4096):
    raw=np.empty((cap+32,3),np.float32)
    tail=post=over=0
    pause=-1
    compare_at=-1
    restart=0
    k=0
    draws=0
    exhausted=0
    check=None
    first=sha256(world.frame().tobytes()).hexdigest()
    while k<len(raw):
        if world.done:
            if tail>=32:
                break
        elif k>=cap or (state.fault and not world.down):
            break
        image=world.frame()
        if k==0:
            c=replay(world)
            c.wish="different hidden aim"
            c.case["phrase"]="withheld"
            assert np.array_equal(c.frame(),image)
            equivalent(net.act(image,state),net.act(c.frame(),replay(state)))
        if k==compare_at:
            other,copy=check
            assert np.array_equal(image,copy.frame()) and state_distance(state.language,other.language)==0.
            equivalent(net.act(image,state),net.act(copy.frame(),other))
            restart=1
        if pause<0 and world.down and world.focus:
            pause=k
            check=challenge(net,state,world,image)
            compare_at=k+10
        command,new=net.act(image,state)
        if new.rng is not state.rng:
            if draws>=pieces:
                # A piece is advanced only after the previous edit has
                # appeared. Do not send any future action from this branch.
                assert not world.down and not world.pending
                exhausted=1
                break
            draws+=1
        state=new
        if world.done:
            tail+=1
            post+=int(bool(command.any()))
        elif world.pending and not world.down and command[2]>=.65:
            over+=1
        raw[k]=command
        world.step(command)
        k+=1
        if k%50000==0:
            print(tag,"ticks",k,"visible",len(world.text),"retries",state.memory.retries,flush=True)
    final=bool(world.done and tail==32)
    record=dict(draws=draws,exhausted=exhausted,first=first,used=k,submitted=int(world.done),release=world.release or 0,after=post,over=over,
                pending=len(world.pending),late=tail,held=int(world.down),dropped=world.dropped,
                presses=world.attempts,applied=world.applied,early=world.early,misses=world.missed,
                wrong=world.wrong_field,typed=world.typed,ink=len(world.text),lines=world.row,restart=restart,
                withdrawn=int(pause>=0),pause=pause,fault=state.fault,retries=state.memory.retries)
    record["clean"]=int(final and not (post or over or world.down or world.pending or world.wrong_field
                                    or world.early or state.fault or world.missed) and restart and pause>=0)
    return state,raw[:k].copy(),record


def save_turn(folder,label,record,tape,content):
    raw=content.encode("ascii")
    arrays=folder/(label+".npy")
    words=folder/(label+".private")
    truth=folder/(label+".json")
    record.update(text=sha256(raw).hexdigest(),trace=sha256(tape.tobytes()).hexdigest())
    if arrays.exists():
        assert np.array_equal(np.load(arrays,allow_pickle=False),tape)
    else:
        def save(p):
            with p.open("xb") as fp:
                np.save(fp,tape,allow_pickle=False)
        atomic(arrays,save)
    if words.exists():
        assert words.read_bytes()==raw
    else:
        atomic(words,lambda p:p.write_bytes(raw))
    if truth.exists():
        old=json.loads(truth.read_bytes())
        assert dict(record,seconds=old["seconds"])==old
    else:
        store(truth,record)


def simulation(root,arm,i):
    tag=arm+str(i)
    folder=root/("v2ribbonscreen"+tag)
    folder.mkdir(exist_ok=True)
    net=Ribbon(root,tag)
    bank,signature=atlas(root)
    meta=dict(run=tag,seed=i,packet=stamp(),bank=signature,driver=source("ribbon_screen"),
              actor=source("ribbon_cell"),surface=source("ribbon_world"),optic=source("keyway_cell"),
              port=source("ribbon_port"),prior=source("galley_cell"),**net.proof)
    receipt=folder/"settings.json"
    if receipt.exists():
        assert json.loads(receipt.read_bytes())==meta
    else:
        store(receipt,meta)
    for branch in SECTIONS:
        prompts=questions(0,branch)
        if (folder/(branch+".done")).is_file():
            continue
        live=net.birth()
        trial=[]
        for j,q in enumerate(prompts):
            start=time.monotonic()
            key=branch+str(j)
            case=scene(branch,j)
            world=Editor(bank,case,q)
            bound,ceiling=limit(branch,j)
            if j and branch=="long":
                clone=replay(live)
                equivalent(net.act(world.frame(),live),net.act(world.frame(),clone))
                live=clone
            live,tape,rec=write(net,live,world,ceiling,tag+" "+key,bound)
            assert world.text.isascii()
            evidence=grade(0,branch,j,world.send,"end" if world.done else "lost")
            rec.update(arm=arm,seed=i,branch=branch,turn=j,cap=ceiling,**evidence,seconds=time.monotonic()-start)
            save_turn(folder,key,rec,tape,world.text)
            print(tag,key,rec["used"],rec["ink"],rec["words"],rec["clean"],rec["fault"],
                  rec["answered"],round(rec["seconds"],2),flush=True)
            trial.append(key)
            if not world.done or not rec["clean"]:
                break
        store(folder/(branch+".done"),trial)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    with torch.inference_mode():
        simulation(a.root,a.arm,a.seed)
