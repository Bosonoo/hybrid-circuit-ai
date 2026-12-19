"""Independently score light, copy, state separation and wiring. No motor credit."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from envelope_cell import Envelope
from envelope_world import groups,create,FIXTURE
from envelope_eye import sense
from envelope_role import init
from parcel_world import optical,mark
from visitkeys import reference


def sameness(a,b):
    if isinstance(a,tuple):
        return len(a)==len(b) and all(sameness(x,y) for x,y in zip(a,b))
    return np.array_equal(a,b)


def pair(f,policy,plan,idx):
    histories=[]
    direct=[]
    errors=[]
    for rev in (0,1):
        scene=create(f,plan,rev,idx)
        light=np.array(scene.frame())
        target=scene._gold
        scene._gold="aaa" if target!="aaa" else "bbb"
        altered=np.array(scene.frame())
        assert np.array_equal(light,altered)
        scene._gold=target
        initial=policy.initial()
        before,mid,diag=policy.tick(light,initial)
        assert sameness((before,mid,diag),policy.tick(altered,initial))
        expected=[optical(scene.lesson),optical(scene.extra)]
        sensed=sense(policy.eye,light)
        errors.append([int(np.sum(a!=b)) for a,b in zip(sensed,expected)])
        direct.append(policy.integrate(initial,expected))
        scene.page="answer"
        frame=np.array(scene.frame())
        histories.append((mid,frame,target))
    assert np.array_equal(histories[0][1],histories[1][1])
    q=optical(scene.question)
    frame=histories[0][1]
    z=sense(policy.eye,frame,True)[0]
    rows=[]
    for rev,(state,_,target) in enumerate(histories):
        other=histories[1-rev][0]
        later=histories[1-rev][2]
        def correct(h,value=target):
            dist=h.contacts.argmax(1)
            return int(np.array_equal(dist,optical(value+".")[0,:3]-1) and h.events[2]==1.)
        expected=policy.integrate(direct[rev],[q],True)
        fresh=policy.tick(frame,state)[1]
        opposite=policy.tick(frame,state._replace(roles=other.roles))[1]
        erased=policy.tick(frame,state._replace(roles=init()))[1]
        a,b=errors[rev]
        rows.append(dict(fresh=int(plan["fresh"]),group=plan["group"],reverse=rev,role=idx,
                         lesson_error=a,other_error=b,question_error=int((q!=z).sum()),
                         exact=int(a+b==0 and np.array_equal(q,z)),direct=correct(expected),
                         visible=correct(fresh),swapped=correct(opposite,later),erased=correct(erased),
                         intact=int(sameness(other.roles,state.roles)),first=mark(state.roles.bank),
                         image=mark(frame)))
    return rows


def run(f,root,kind,seed):
    start=time.perf_counter()
    actor=Envelope(root,kind,seed)
    rows=[]
    for plan in groups():
        for idx in (0,1,2):
            rows.extend(pair(f,actor,plan,idx))
    for key in ("lesson_error","other_error","question_error","exact","direct","visible","swapped","erased"):
        print(kind,seed,key,sum(x[key] for x in rows),len(rows),flush=True)
    result=dict(kind=kind,seed=seed,fixture=FIXTURE,rows=rows,**actor.record,seconds=time.perf_counter()-start)
    d=root/("v2envelopelook"+kind+str(seed))
    d.mkdir()
    with (d/"check.json").open("x") as out:
        json.dump(result,out,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fixture",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[1,2,3])
    a=p.parse_args()
    f=reference(a.fixture)
    for seed in a.seeds:
        for kind in ("rc","gru"):
            run(f,a.root,kind,seed)
