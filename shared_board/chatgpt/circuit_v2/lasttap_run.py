"""What does a visual policy actually do once the typing task stops scoring?"""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from parcel_world import HELD,mark
from envelope_world import groups
from hold_world import plans,task,MODES
from hold_cell import HoldPage
from envelope_run import intended
from visitkeys import reference,FIXTURE
from postmark_surface import Frame


def cases(offset=0):
    taken={x for q in (*groups(),*plans()) for x in q["rename"] or ()}
    taken.update(q["alternative"] for q in plans())
    if offset:
        taken.update(n for q in cases() for n in q["rename"])
    r=random.Random(188015+offset)
    names=r.sample([k for k in HELD if k not in taken],12)
    for j,label in enumerate(("standard","left","shuffle","combined")):
        yield dict(label=label,group=j,layout=1102103+239*j+offset,receive_form=j%2==1,
                   left=j%2==1,shuffle=j>=2,fresh=True,delay=16 if j==3 else 0,drop=j==3,
                   rename=names[3*j:3*j+3])


def stats(a):
    down=False
    pressed=released=0
    for p in a[:,2]:
        if down and p<=.35:
            released+=1
            down=False
        elif not down and p>=.65:
            pressed+=1
            down=True
    size=np.linalg.norm(a[:,:2],axis=-1)
    return dict(levels=int((a[:,2]>=.65).sum()),peaks=float(a[:,2].max()),
                down_edges=pressed,up_edges=released,remains=int(down),moving=int((size>.1).sum()),
                peak_step=float(size.max()),path=float(size.sum()),raw=mark(a))


def tail(f,actor,desk,state,cancel):
    world=copy.deepcopy(desk)
    if cancel:
        world.page="done"
        world.submitted=None
    assert not world.down and world.page=="done" and not world.pending
    eye=Frame(f)
    inputs=sha256()
    issued=[]
    actual=changes=0
    travel=0.
    for i in range(32):
        rgb=eye.frame(world)
        if i==0 or i==31:
            assert np.array_equal(rgb,np.asarray(world.frame()))
        inputs.update(rgb.tobytes())
        drive,state=actor.tick(rgb,state)
        issued.append(drive)
        x,y,held=world.x,world.y,world.down
        world._step(*map(float,drive))
        delta=np.hypot(world.x-x,world.y-y)
        travel+=delta
        changes+=int(delta>.1)
        actual+=int(not held and world.down)
    a=np.stack(issued)
    summary=stats(a)
    passed=int(not any(summary[k] for k in ("levels","moving","remains")) and not actual and not world.down and not changes)
    return dict(test="cancel" if cancel else "after",**summary,applied=actual,changed=changes,travel=float(travel),
                held=int(world.down),images=inputs.hexdigest(),quiet=passed),a


def visit(f,actor,plan,rev,role,mode):
    state=actor.initial()
    world=task(f,plan,rev,role,mode)
    eye=Frame(f)
    trace=[]
    pending=None
    target=world._gold
    select=mode=="point"
    wrong=pushed=released=0
    while world.t<640 and world.page!="done":
        light=eye.frame(world)
        drive,nxt=actor.tick(light,state)
        if not world.down and drive[2]>=.65:
            if world.page=="answer" and (select or len(world.text)==3):
                pending=(copy.deepcopy(world),copy.deepcopy(state))
        before=world.down
        expect=target if select and world.page=="answer" else intended(world,target)
        trace.append(drive)
        world._step(*map(float,drive))
        if world.down and not before:
            pushed+=1
            wrong+=int(world.pressed!=expect)
        if before and not world.down:
            released+=1
        state=nxt
    primary=np.stack(trace)
    required=2 if select else 6+int(plan["drop"])
    q=world.score()
    success=(q["exact"] and q["edits"]==(0 if select else 3) and pushed==required==released
             and world.page=="done" and not any((wrong,q["held"],q["outstanding"],q["early_send"],q["misses"])))
    prefix=mark(primary[:pending[0].t]) if pending is not None else ""
    common=dict(group=plan["group"],condition=plan["label"],layout=plan["layout"],rev=rev,role=role,mode=mode,
                ticks=len(trace),attempts=pushed,release=released,incorrect=wrong,exact=int(q["exact"]),
                misses=q["misses"],early=q["early_send"],waiting=q["outstanding"],button=int(q["held"]),
                edits=q["edits"],finished=int(world.page=="done"),passed=int(success),
                split=pending[0].t if pending else -1,prefix=prefix,commands=mark(primary))
    branches=[]
    traces=[primary]
    if success:
        assert pending is not None and pending[0].t<len(trace)
        for prior,st,cut in ((world,state,False),(*pending,True)):
            report,a=tail(f,actor,prior,st,cut)
            branches.append(report)
            traces.append(a)
    return dict(**common,tests=branches),traces


def run(f,root,kind,seed,edition="initial"):
    if edition=="initial":
        actor=HoldPage(root,kind,seed)
    else:
        from lasttap_cell import Revised
        actor=Revised(root,kind,seed)
    home=root/("v2lasttap"+edition+kind+str(seed))
    home.mkdir()
    history=[]
    tapes=[]
    start=time.monotonic()
    with (home/"events.jsonl").open("x") as log:
        for setting in cases(0 if edition!="fresh" else 52303):
            for rev in (0,1):
                for role in (0,1,2):
                    for mode in MODES:
                        case,paths=visit(f,actor,setting,rev,role,mode)
                        case["index"]=len(tapes)
                        tapes.extend(paths)
                        history.append(case)
                        log.write(json.dumps(case,allow_nan=False)+"\n")
                        log.flush()
            print(edition,kind,seed,len(history),sum(t["passed"] for t in history),
                  sum(q["quiet"] for t in history for q in t["tests"]),round(time.monotonic()-start,1),flush=True)
    file=home/"actions.npz"
    with file.open("xb") as fp:
        np.savez_compressed(fp,*tapes)
    sources=["lasttap_run","hold_cell","hold_world","envelope_cell","postmark_surface"]
    if edition!="initial":
        sources.append("lasttap_cell")
    report=dict(edition=edition,kind=kind,seed=seed,rows=history,fixture=FIXTURE,weights=actor.proof["weights"],
                digest=sha256(file.read_bytes()).hexdigest(),wall=time.monotonic()-start,
                programs={k:sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest() for k in sources})
    with (home/"score.new").open("x") as fp:
        json.dump(report,fp,allow_nan=False)
    (home/"score.new").rename(home/"score.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fixture",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--edition",choices=("initial","revision","fresh"),default="initial")
    p.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=(1,2,3))
    p.add_argument("--kind",nargs="+",choices=("rc","gru"),default=("rc","gru"))
    options=p.parse_args()
    fixture=reference(options.fixture)
    for seed in options.seeds:
        for kind in options.kind:
            run(fixture,options.root,kind,seed,options.edition)
