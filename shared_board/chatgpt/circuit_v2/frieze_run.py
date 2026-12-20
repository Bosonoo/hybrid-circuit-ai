"""Calibration with privileged illustration currents and a shared relative hand."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frieze_fit import LOCK,mark,load,receipt,write
from frieze_deck import exams,freeze
from frieze_cell import Hand,LIMIT,SLOTS,OPTIONS,COUNT,CYCLE
from frieze_world import Strip
from frieze_grade import grade


def charge(targets):
    return np.eye(COUNT,dtype=np.float32)[list(targets)]


def compare(a,b):
    return (np.array_equal(a.strengths,b.strengths) and a[1:]==b[1:])


def draw(hand,state,world,test=0):
    starts=[]
    replay=cancel=0
    twin=None
    tape=[]
    for j in range(LIMIT):
        cmd,state=hand.tick(world.frame(),state)
        world.step(cmd)
        tape.append(cmd)
        if state.beat==1:
            starts.append(j)
        if twin is not None and replay<10:
            w,s=twin
            a,t=hand.tick(w.frame(),s)
            w.step(a)
            assert np.array_equal(cmd,a) and compare(state,t)
            assert w.pen==world.pen and w.down==world.down and (w.x,w.y)==(world.x,world.y)
            twin=(w,t)
            replay+=1
        if world.down and state.slot==test and twin is None:
            twin=copy.deepcopy((world,state))
            stop=copy.deepcopy(world)
            stop.cancel()
            a,n=hand.tick(stop.frame(),state)
            stop.step(a)
            cancel=int(n.failed==1 and not a.any() and not stop.down and stop.pen==world.pen)
        if state.slot==SLOTS or state.failed:
            zero,n=hand.tick(world.frame(),state)
            assert not zero.any()
            break
    return np.array(tape,dtype=np.float32),dict(starts=starts,restored=replay,released=cancel,
                       failed=state.failed,slot=state.slot,test=test)


def scan(weights,seed,mode,d):
    hand=Hand(weights,seed,mode)
    w=Strip(d["layout"])
    state=hand.start(charge(d["contacts"]))
    tape,events=draw(hand,state,w,d["index"]%SLOTS)
    details,score,y=grade(d["layout"],d["contacts"],tape,events["starts"],events["failed"])
    assert w.pen==y.pen and w.down==y.down and w.presses==y.presses and (w.x,w.y)==(y.x,y.y)
    assert events["slot"]<=len(events["starts"])
    rec=dict(index=d["index"],seed=seed,mode=mode,trace=mark(tape.tobytes()),
      image=mark(w.image.tobytes()),**events,parts=details,result=score)
    return rec,tape


def sources():
    return {f:receipt(f) for f in ("frieze_world","frieze_grade","frieze_run","penname_world","penname_cell")}


def execute(root,seed,mode):
    assert freeze()==LOCK
    weights,cfg=load(root,seed)
    p=root/("v2frieze"+mode+str(seed))
    p.mkdir(exist_ok=True)
    tests=sources()
    meta=dict(weights=cfg["sha"],lock=LOCK,seed=seed,arm=mode,files=tests,limit=LIMIT)
    write(p/"settings.json",meta)
    prior=mark((p/"settings.json").read_bytes())
    sums=[]
    for d in exams():
        path=p/("trial"+str(d["index"])+".json")
        tape=path.with_suffix(".npy")
        start=time.perf_counter()
        if not path.exists():
            record,actions=scan(weights,seed,mode,d)
            if not tape.exists():
                with tape.open("xb") as f:
                    np.save(f,actions,allow_pickle=False)
            assert np.array_equal(np.load(tape,allow_pickle=False),actions)
            write(path,dict(**record,setting=prior,seconds=time.perf_counter()-start))
        row=json.loads(path.read_bytes())
        assert row["setting"]==prior and row["trace"]==mark(np.load(tape,allow_pickle=False).tobytes())
        sums.append(mark(path.read_bytes()))
        if len(sums)%8==0:
            print(seed,mode,len(sums),flush=True)
    write(p/"complete.json",dict(setting=prior,receipts=sums))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("mode",choices=OPTIONS)
    args=p.parse_args()
    execute(args.root,args.seed,args.mode)
