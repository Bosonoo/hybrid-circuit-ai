"""Fork a held Continue press and score recognition, copying and recall."""
import argparse
import copy
import time
import json
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hold_cell import HoldPage,Page
from hold_world import task,plans,MODES,FIXTURE
from envelope_world import mark
from envelope_run import intended,roundtrip,LIMIT
from envelope_check import sameness
from postmark_surface import Frame
from visitkeys import reference
from parcel_world import answers


def remember(f,actor,plan,rev):
    # The actor sees a neutral common prefix. No answer condition yet.
    env=task(f,plan,rev,0,"type")
    eye=Frame(f)
    state=actor.initial()
    actions=[]
    inputs=sha256()
    while env.t<LIMIT:
        light=eye.frame(env)
        drive,nxt=actor.tick(light,state)
        if env.down and drive[2]<=.35:
            saved=Page(roundtrip(state.charge),state.channel.copy(),state.pressed)
            assert sameness(saved,state)
            return (copy.deepcopy(env),saved,light.copy(),drive,np.stack(actions),inputs.hexdigest())
        env._step(*map(float,drive))
        actions.append(drive)
        inputs.update(light.tobytes())
        state=nxt
    return None


def asleep(actor,state):
    # No mode switch or host input. An exact fixed point allows induction
    # for 360 identical blank ticks. It does not prove any active reasoning.
    blank=np.full((450,800,3),255,np.uint8)
    drive,one=actor.tick(blank,state)
    if np.array_equal(drive,np.zeros(3)) and sameness(one,state):
        return state,True
    for _ in range(359):
        drive,one=actor.tick(blank,one)
    return one,False


def grade(f,actor,plan,rev,role,mode,fork):
    first,saved,release,cmd,common,proof=fork
    world=copy.deepcopy(first)
    surface=task(f,plan,rev,role,mode)
    # Only the future view, question and answer-side scoring criterion differ.
    for name in ("mode","question","_gold","sample"):
        setattr(world,name,getattr(surface,name))
    assert world.down and world.page=="lesson"
    state=copy.deepcopy(saved)
    eye=Frame(f)
    rgb=eye.frame(world)
    assert np.array_equal(rgb,release) and np.array_equal(rgb,np.array(world.frame()))
    applied,s=actor.tick(rgb,state)
    assert np.array_equal(cmd,applied)
    assert sameness(s,actor.tick(release,saved)[1]) and not s.channel.any()
    start=len(common)
    trace=list(common)
    trace.append(applied)
    world._step(*map(float,applied))
    state=s
    next_ok=world.page=="answer" and not world.down and world.misses==0
    direction="ok" if next_ok else "continue"
    target=world._gold
    onsets=int(next_ok)
    lifted=int(next_ok)
    wrong=error=0
    choice=direct=delay=steady=-1
    focus=0
    planned=-1
    while world.t<LIMIT and world.page!="done":
        frame=eye.frame(world)
        drive,after=actor.tick(frame,state)
        if world.t==start+1:
            assert np.array_equal(frame,np.array(world.frame()))
            choice=int(after.channel.argmax()) if after.channel.any() else -1
            planned=int(np.array_equal(after.charge.contacts.argmax(1),answers([target])[0]))
            if mode=="type":
                direct=planned
                later,same=asleep(actor,after)
                steady=int(same)
                delay=int(np.array_equal(later.charge.contacts.argmax(1),answers([target])[0]))
            if choice!=MODES.index(mode) and direction=="ok":
                direction="surface"
            elif not planned and direction=="ok":
                direction="read"
        before=world.down
        edits=world.edits
        expect=target if mode=="point" else intended(world,target)
        world._step(*map(float,drive))
        state=after
        trace.append(drive)
        if world.down and not before:
            onsets+=1
            wrong+=int(world.pressed!=expect)
        if before and not world.down:
            lifted+=1
        if world.focus and not focus:
            focus=world.t
        if world.edits!=edits and not target.startswith(world.text):
            error+=1
        if direction=="ok":
            if wrong:
                direction="wrong_contact"
            elif world.misses:
                direction="miss"
            elif world.premature:
                direction="early"
            elif error:
                direction="wrong_edit"
            elif world.pending and world.down:
                direction="overlap"
    z=world.score()
    required=2 if mode=="point" else 6+int(plan["drop"])
    if direction=="ok":
        if not z["exact"]:
            direction="submission" if world.page=="done" else "timeout"
        elif z["edits"]!=(0 if mode=="point" else 3) or onsets!=required or lifted!=required:
            direction="count"
        elif world.mode!="point" and not focus:
            direction="missing_focus"
        elif z["held"] or z["outstanding"]:
            direction="pending"
    a=np.stack(trace)
    assert a.shape==(world.t,3) and a.dtype==np.float32 and np.isfinite(a).all()
    return dict(group=plan["group"],label=plan["label"],fresh=int(plan["fresh"]),layout=plan["layout"],
                rev=rev,role=role,mode=mode,arm=choice,planned=planned,direct=direct,delayed=delay,steady=steady,
                ticks=len(a),prefix=start,focus=focus,presses=onsets,releases=lifted,wrong=wrong,edits=world.edits,
                altered=error,misses=world.misses,held=int(world.down),early=z["early_send"],pending=z["outstanding"],
                submitted=int(world.page=="done"),exact=int(z["exact"]),failure=direction,passed=int(direction=="ok"),
                lesson=proof,screen=mark(release),memory=mark(saved.charge.roles.bank),
                commands=mark(a[:start+1]),path=mark(a)),a


def visit(f,actor,plan):
    for rev in (0,1):
        fork=remember(f,actor,plan,rev)
        if fork is None:
            # Preserve this entire failed prefix as a gate failure.
            yield dict(group=plan["group"],rev=rev,mode="prefix",failure="continue",passed=0),np.empty((0,3),np.float32)
            continue
        if plan["label"]=="control":
            yield grade(f,actor,plan,rev,0,"copy",fork)
            continue
        for role in (0,1,2):
            for mode in MODES:
                yield grade(f,actor,plan,rev,role,mode,fork)


def run(f,root,kind,seed):
    actor=HoldPage(root,kind,seed)
    home=root/("v2holdpage"+kind+str(seed))
    home.mkdir()
    rows=[]
    paths=[]
    start=time.monotonic()
    with (home/"events.jsonl").open("x",encoding="ascii") as fp:
        for plan in plans():
            for t,a in visit(f,actor,plan):
                rows.append(t)
                paths.append(a)
                fp.write(json.dumps(t,allow_nan=False)+"\n")
                fp.flush()
            print(kind,seed,plan["group"],len(rows),sum(t["passed"] for t in rows),
                  rows[-1]["failure"],round(time.monotonic()-start,1),flush=True)
    source=home/"actions.npz"
    with source.open("xb") as out:
        np.savez_compressed(out,*paths)
    with (home/"score.new").open("x") as fp:
        json.dump(dict(fixture=FIXTURE,kind=kind,seed=seed,**actor.proof,rows=rows,
                       sha=sha256(source.read_bytes()).hexdigest(),elapsed=time.monotonic()-start,
                       source={name:sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest()
                               for name in ("hold_run","hold_cell","hold_light","hold_world","hold_role","envelope_cell",
                                            "envelope_eye","postmark_cell","porthole_cell")}),fp,allow_nan=False)
    (home/"score.new").rename(home/"score.json")


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("fixture",type=Path)
    q.add_argument("data",type=Path)
    q.add_argument("kind",choices=("rc","gru"))
    q.add_argument("seed",type=int,choices=(1,2,3))
    a=q.parse_args()
    run(reference(a.fixture),a.data,a.kind,a.seed)
