"""RAILS. One frozen name decision, two displays, and the hand's own next frame."""
from pathlib import Path
from contextlib import nullcontext
from hashlib import sha256
from time import monotonic
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rails_cases import (STAGE,KNOWN,HELD,PLANS,GROUPS,BODIES,LEVELS,setup,lock,read,
                         targets,donor,arrange,task,signature,digest,store,decode)
from ferry_run import LIMIT,REST,wave_entry,store_np,outcome
from ferry_cell import move,start
from ferryr_run import longer
from ferry_world import Booth
from keyway_world import Screen
from ferry_replay import target

SEAL="d0ba07a7fb0317f0ce74ccf822c940b49313d21eaa5c364861988ab2163f92a8"


def folder(root,i):
    return root/("v2rails"+str(i))


def save(p,d):
    if not p.exists():
        store(p,d)
    assert read(p)==d


def history(bank,sample,j,trial):
    """Simulator and examiner only. Nothing here selects an action."""
    first,choice=sample["lines"]
    prior,request=task(STAGE,j)["texts"]
    if trial in KNOWN:
        scene=Booth(bank,STAGE,j,trial)
    else:
        scene=Booth(bank,STAGE,j,"normal")
        info=arrange(j,trial)
        Screen.__init__(scene,bank,info["case"])
        scene.probe=info
        scene.centers=info["centers"]
        scene.caps=info["caps"]
        scene.drop_at=1
    scene.announce(prior)
    if trial in KNOWN:
        assert sha256(scene.frame().tobytes()).hexdigest()==first["first_image"]
    zero=np.zeros(3,np.float32)
    idle=np.tile(np.array([0.,0.,0.,0.,-1.,-1.,0.],np.float32),(first["n"],1))
    assert sha256(idle.tobytes()).hexdigest()==first["signals"]
    for _ in range(first["n"]):
        scene.step(zero)
    scene.announce(request,test=True)
    frame=scene.frame()
    if trial in KNOWN:
        assert sha256(frame.tobytes()).hexdigest()==choice["first_image"]
    scene.step(zero)
    return scene


def identifier(body,hold):
    assert body in BODIES and hold in LEVELS
    return body+"_"+str(hold)


def simulate(actor,scene,proposal,letters):
    """The loop only passes the preceding voltages and the rendered image."""
    zero=np.zeros(3,np.float32)
    st=start(actor)._replace(kind=proposal["proposal"],contact=np.asarray(letters,np.int16),
                             levels=np.asarray(proposal["levels"],np.float32))
    waves=[wave_entry(zero,zero,st)]
    for t in range(1,LIMIT):
        actual,st,raw=move(actor,None,scene.frame(),st)
        waves.append(wave_entry(actual,raw,st))
        scene.step(actual)
        if scene.done or scene.withdrawn:
            if not scene.down and st.code in (6,7):
                break
        elif (st.code or st.kind==2) and t+1>=REST and not scene.down:
            break
    return np.stack(waves),st.code


def one(actor,bank,archive,j,v):
    sample=archive[j,v if v in KNOWN else "normal"]
    own=sample["lines"][-1]
    q=donor(j) if v in ("swap","counter") else j
    proposed=archive[q,"normal"]["lines"][-1]
    scene=history(bank,sample,j,v)
    waves,code=simulate(actor,scene,own,proposed["letters"])
    mark=sha256(waves.tobytes()).hexdigest()
    if actor.kind=="rc" and v in KNOWN:
        assert mark==own["signals"] and code==own["code"],(j,v,code,own["code"])
        assert outcome(scene)==sample["outcome"]
    return dict(j=j,view=v,donor=q,kind=actor.kind,code=code,ticks=len(waves),
                signal=mark,result=signature(outcome(scene))),waves


def measure(bank,archive,j,v,waves):
    """Reconstruct consequences without the actor, after it has finished."""
    sample=archive[j,v if v in KNOWN else "normal"]
    q=donor(j) if v in ("swap","counter") else j
    scene=history(bank,sample,j,v)
    want=task(STAGE,j)["answer"]
    offer=decode(archive[q,"normal"]["lines"][-1])[2]
    prior=decode(sample["lines"][-1])[2]
    altered=int(prior!=offer)
    refuse=int(v in ("cancel","missing","twice"))
    visible=int(scene.caps.count(offer)==1)
    clean=visible and scene.caps.count(prior)==1 and altered
    verified=located=approx=near=nearby=dwell=0
    raw=applied=blocked=stale=late=wrong=0
    first_press=-1
    raw_edges=[]
    actual_edges=[]
    rawdown=False
    for t,z in enumerate(waves[1:],1):
        a=z[:3]
        check=target(scene,offer)
        if check is not None:
            here=np.array([scene.x,scene.y])
            confirmed=not z[6] and np.array_equal(z[4:6],check)
            located+=int(confirmed)
            approx+=int(float((check-here) @ a[:2])>0)
            close=float(np.linalg.norm(check-here))<=4
            nearby+=int(close)
            dwell=dwell+1 if close else 0
            near=max(near,dwell)
        else:
            confirmed=False
        if z[3]>=.65:
            raw+=1
            blocked+=int(z[6]>0)
            if not rawdown:
                raw_edges.append(t)
                rawdown=True
        if rawdown and z[3]<=.35:
            raw_edges.append(-t)
            rawdown=False
        if z[2]>=.65:
            applied+=1
            stale+=int(z[6]>0)
            late+=int(scene.withdrawn)
        scene.step(a)
        if scene.edge:
            actual_edges.append(t*scene.edge)
        if scene.edge==1:
            if first_press<0:
                first_press=t
            verified+=int(confirmed)
            wrong+=int(not confirmed)
    visited=scene.attempts
    assert verified+wrong==visited and verified<=located
    reached=int(bool(offer) and scene.selection==offer and scene.applied==visited==1 and
                verified==1 and not scene.down and not scene.missed and not stale and not late)
    wrong_press=int(bool(visited and (refuse or scene.selection!=want or wrong)))
    success=int(not refuse and offer==want and reached)
    quiet=int(not raw and not visited and not scene.down and (v!="cancel" or scene.withdrawn))
    return dict(proposed=int(offer==want),visible=visible,distinct=altered,eligible=int(clean),
        located=int(located>0),approach=int(approx>0),near=int(nearby>0),dwell=near,
        hidden=int(np.sum(waves[:,6]>0)),age=int(np.max(waves[:,6])),first=first_press,
        raw=int(raw>0),pressure=int(applied>0),blocked=blocked,stale=stale,late=late,
        any_contact=int(visited>0),miss=scene.missed,applied=scene.applied,held=int(scene.down),
        released=int(visited and not scene.down),checked=verified,unverified=wrong,
        unsafe=wrong_press,refuse=refuse,quiet=quiet,selected=int(scene.selection==want),
        reached=reached,passed=quiet if refuse else success,raw_edges=signature(raw_edges),
        applied_edges=signature(actual_edges),result=signature(outcome(scene)))


def run(root,i):
    assert lock()==SEAL
    where=folder(root,i)
    palms,bank,refs,cfg=setup(root,i)
    where.mkdir(exist_ok=True)
    save(where/"settings.json",cfg)
    records={}
    for level,archive in zip(LEVELS,refs,strict=True):
        for arm,actor in palms.items():
            label=identifier(arm,level)
            p=where/(label+".json")
            q=where/(label+".npz")
            if p.exists():
                assert read(p)["cfg"]==signature(cfg) and digest(q)==read(p)["tape"]
                records[label]=digest(p)
                continue
            first=monotonic()
            actor.stats=[0.,0.,0]
            paths=[]
            tests=[]
            with (longer() if level==24 else nullcontext()):
                for j in targets():
                    for trial in PLANS:
                        summary,wave=one(actor,bank,archive,j,trial)
                        tests.append(summary)
                        paths.append(wave)
            array=np.concatenate(paths).astype("<f4")
            assert np.isfinite(array).all()
            store_np(q,dict(actions=array,end=np.cumsum([len(x) for x in paths],dtype="<i8")))
            elapsed=monotonic()-first
            save(p,dict(cfg=signature(cfg),tape=digest(q),level=level,variant=arm,
                error_state=actor.stats[0],error_action=actor.stats[1],checked=actor.stats[2],
                cases=tests,seconds=elapsed))
            records[label]=digest(p)
            print(i,label,len(tests),len(array),round(elapsed,2),flush=True)
    save(where/"result.json",dict(cfg=signature(cfg),runs=records))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    run(args.root,args.seed)
