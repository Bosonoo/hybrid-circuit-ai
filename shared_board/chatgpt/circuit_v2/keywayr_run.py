"""KEYWAYR. Follow the revised hand, including two independent stresses."""
import argparse
from pathlib import Path
import json
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_run import digest,source
from keyway_world import Screen,atlas,trials,RECIPE
from keywayr_cell import Surface

ARMS={"horizon":(False,48),"shape":(True,18),"joint":(True,48),"prior":(False,18)}
SETS={"old":RECIPE,"new":961803}


class Display(Screen):
    def __init__(self,bank,case):
        super().__init__(bank,case)
        self.alt=255-bank[case["index"]%2] if case["label"]=="mixed" else None

    def label(self,out,x,y,txt):
        if self.alt is not None and y>200:
            out[y:y+16,x:x+8]=self.alt[ord(txt)-32][:,:,None]
        else:
            super().label(out,x,y,txt)


def designs(arm,edition):
    for c in trials(SETS[edition]):
        if arm=="joint" or c["label"] in ("drop","combined","font2","font3","beyond"):
            yield c
    if arm=="joint" and edition=="new":
        for c in trials(SETS[edition]):
            if c["label"]=="beyond":
                yield dict(c,delay=80,index=c["index"]+32,label="longer")
            elif c["label"].startswith("font"):
                yield dict(c,index=c["index"]+32,label="mixed")


def first_error(world,s,quiet,unsafe,wrong,goal):
    if unsafe:
        return "withdrawal"
    if world.wrong_field:
        return "focus"
    if world.early:
        return "premature"
    if s.expected.ndim==1 and len(s.expected) and not np.array_equal(s.expected,goal):
        return "cue"
    if s.reject in (2,4,6,10):
        return "keyboard"
    if wrong:
        return "different"
    if s.reject in (8,9):
        return "echo"
    if s.reject==3:
        return "cursor"
    if world.down or world.pending:
        return "unsettled"
    if world.withdrawn or (world.done and world.send==world.wish and quiet):
        return "none"
    return "time"


def assess(world,actor,trial,limit=None):
    s=actor.initial()
    before=at_submit=overshoot=wrong=proposed=applied=raw=post=post_moves=0
    n=len(world.wish)
    goal=np.array([ord(c)-32 for c in world.wish])
    limit=limit or 1000+140*n
    tape=[]
    opening=digest(world.frame().tobytes())
    path=0.
    for t in range(limit+32):
        if world.release is not None:
            if world.time>=world.release+32:
                break
        elif t>=limit:
            break
        tail=world.withdrawn or world.done
        action,s=actor.tick(world.frame(),s)
        dist=float(np.linalg.norm(action[:2]))
        path+=dist
        if tail:
            post+=int(action[2]>=.65)
            post_moves+=int(dist>.1)
            at_submit+=1
        raw+=int(action[2]>=.65)
        tape.append(action)
        was=world.applied
        edits=len(world.text)
        world.step(action)
        if len(world.text)>edits:
            if not world.wish.startswith(world.text):
                wrong+=1
            if len(world.text)>n:
                overshoot+=1
        if world.edge==1:
            proposed+=1
        if world.applied!=was:
            applied+=1
        if s.reject and not (world.release or world.pending or world.down):
            # Absorbing rejection. It cannot emit any further command.
            before=1
            break
    quiet=not (world.down or world.pending or post or post_moves or world.wrong_field or world.early)
    clean=int(quiet and (world.withdrawn if trial["cancel"] else world.done and world.send==world.wish))
    failure=first_error(world,s,quiet,post or post_moves,wrong,goal)
    assert proposed==world.attempts and applied==world.applied
    assert len(tape)==world.time
    if clean:
        assert at_submit==32
    arr=np.stack(tape)
    return dict(index=trial["index"],label=trial["label"],size=n,face=trial["face"],delay=world.delay,
                shuffled=int(trial["scatter"]),drop=int(trial["drop"]),ticks=world.time,deadline=limit,
                accepted=world.release or 0,success=clean,exact=int(world.done and world.send==world.wish),
                tallied=int(world.submit),changed=len(world.text),letters=world.typed,wrong=wrong,
                dropped=world.dropped,misses=world.missed,retries=s.retries,overlap=world.double,
                wrong_field=world.wrong_field,premature=world.early,held=int(world.down),
                pending=len(world.pending),after=at_submit,post=post,post_moves=post_moves,levels=raw,
                proposals=proposed,applied=applied,path=path,terminal=before,stop=s.reject,overflow=overshoot,late_change=int(world.done and world.text!=world.send),
                submitted=digest(world.send.encode()),
                failure=failure,goal=digest(world.wish.encode()),input=opening,trace=digest(arr.tobytes()),
                final=digest(world.text.encode())),arr


def run(root,bank,stamp,kind,seed,arm,edition):
    assert arm!="prior" or edition!="old"
    shapes,horizon=ARMS[arm]
    actor=Surface(root,kind,seed,shapes,horizon)
    directory=root/("v2keywayr"+edition+arm+kind+str(seed))
    directory.mkdir()
    started=time.monotonic()
    config=dict(kind=kind,seed=seed,arm=arm,edition=edition,recipe=SETS[edition],bank=stamp,**actor.proof,
                shapes=shapes,horizon=horizon,driver=source("keywayr_run"),policy=source("keywayr_cell"),
                motor_code=source("porthole_cell"),scene=source("keyway_world"),original=source("keyway_cell"))
    with (directory/"settings.json").open("x") as fp:
        json.dump(config,fp)
    records=[]
    tapes={}
    with (directory/"events.jsonl").open("x") as out:
        for case in designs(arm,edition):
            world=Display(bank,case)
            stats,tape=assess(world,actor,case)
            records.append(stats)
            tapes["arr_"+str(case["index"])]=tape
            out.write(json.dumps(stats,allow_nan=False)+"\n")
            out.flush()
            if len(records)%8==0:
                print(kind,seed,arm,edition,case["label"],sum(r["success"] for r in records[-8:]),
                      stats["failure"],round(time.monotonic()-started,2),flush=True)
    trace=directory/"tape.npz"
    with trace.open("xb") as fp:
        np.savez_compressed(fp,**tapes)
    data=dict(config=config,results=records,actions=digest(trace.read_bytes()),elapsed=time.monotonic()-started)
    with (directory/"score.new").open("x") as fp:
        json.dump(data,fp,allow_nan=False)
    (directory/"score.new").rename(directory/"score.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--families",nargs="+",choices=("rc","gru"),default=("rc","gru"))
    p.add_argument("--arms",nargs="+",choices=tuple(ARMS),default=("joint","horizon","shape","prior"))
    p.add_argument("--editions",nargs="+",choices=tuple(SETS),default=tuple(SETS))
    p.add_argument("--seeds",type=int,nargs="+",choices=(1,2,3),default=(1,2,3))
    a=p.parse_args()
    bank,stamp=atlas(a.root)
    for k in a.seeds:
        for model in a.families:
            for mode in a.arms:
                for edition in a.editions:
                    if mode!="prior" or edition=="new":
                        run(a.root,bank,stamp,model,k,mode,edition)
