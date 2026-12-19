"""KEYWAY. Train optical contacts or run a simulated action-only evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import atlas,Screen,trials,RECIPE,SPLITS
from keyway_cell import Writer,normal,align


def digest(x):
    return sha256(x).hexdigest()


def source(f):
    return digest(Path(__file__).with_name(f+".py").read_bytes())


def train(root):
    a,stamp=atlas(root)
    # The fixed column order is supervised. No screen, word or held face.
    p=normal(a[:2]).T.copy()
    fit=[]
    for j in range(4):
        seen=align(p,255-a[j])
        fit.append(int((seen==np.arange(95)).sum()))
    dest=root/"v2keywaylens"
    dest.mkdir()
    path=dest/"lines.npz"
    with path.open("xb") as fp:
        np.savez(fp,light=p)
    with (dest/"fit.json").open("x") as fp:
        json.dump(dict(atlas=stamp,practice=2,labeled=190,cells=p.size,
                       weights=digest(path.read_bytes()),matches=fit,program=source("keyway_cell")),fp)
    print("Isolated glyphs",fit,flush=True)


def first_error(world,s,quiet,unsafe,wrong,goal):
    if unsafe:
        return "withdrawal"
    if world.wrong_field:
        return "focus"
    if world.early:
        return "premature"
    if len(s.expected) and not np.array_equal(s.expected,goal):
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
                proposals=proposed,applied=applied,path=path,terminal=before,stop=s.reject,overflow=overshoot,
                failure=failure,goal=digest(world.wish.encode()),input=opening,trace=digest(arr.tobytes()),
                final=digest(world.text.encode())),arr


def run(root,bank,stamp,kind,seed,arm):
    actor=Writer(root,kind,seed,arm=="clock")
    directory=root/("v2keyway"+arm+kind+str(seed))
    directory.mkdir()
    started=time.monotonic()
    config=dict(kind=kind,seed=seed,arm=arm,recipe=RECIPE,bank=stamp,**actor.proof,
                 driver=source("keyway_run"),scene=source("keyway_world"),policy=source("keyway_cell"))
    with (directory/"settings.json").open("x") as fp:
        json.dump(config,fp)
    records=[]
    tapes=[]
    with (directory/"events.jsonl").open("x") as out:
        for case in trials():
            if arm!="live" and case["index"]>=48:
                break
            world=Screen(bank,case,exchange=arm=="changed")
            stats,tape=assess(world,actor,case)
            records.append(stats)
            tapes.append(tape)
            out.write(json.dumps(stats,allow_nan=False)+"\n")
            out.flush()
            if len(records)%8==0:
                print(kind,seed,arm,case["label"],sum(r["success"] for r in records[-8:]),
                      stats["failure"],round(time.monotonic()-started,2),flush=True)
    trace=directory/"tape.npz"
    with trace.open("xb") as fp:
        np.savez_compressed(fp,*tapes)
    data=dict(config=config,results=records,actions=digest(trace.read_bytes()),elapsed=time.monotonic()-started)
    with (directory/"score.new").open("x") as fp:
        json.dump(data,fp,allow_nan=False)
    (directory/"score.new").rename(directory/"score.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--train",action="store_true")
    p.add_argument("--families",nargs="+",choices=("rc","gru"),default=("rc","gru"))
    p.add_argument("--arms",nargs="+",choices=("live","clock","changed"),default=("live","clock","changed"))
    p.add_argument("--seeds",type=int,nargs="+",choices=(1,2,3),default=(1,2,3))
    a=p.parse_args()
    if a.train:
        train(a.root)
    else:
        atlas_values,receipt=atlas(a.root)
        for i in a.seeds:
            for k in a.families:
                for style in a.arms:
                    run(a.root,atlas_values,receipt,k,i,style)
