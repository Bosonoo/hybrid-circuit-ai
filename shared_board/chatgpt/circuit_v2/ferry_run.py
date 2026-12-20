"""FERRY. Consecutive visible turns, with private numerical records for replay."""
from pathlib import Path
from hashlib import sha256
import argparse
import io
import sys
import time
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_train import signature,digest,store,atomic
from galley_run import replay,state_distance,codes
from dovetail_train import directory,restore,digest_array,vector,setup
from dovetail_sense import runner
from dovetail_cases import BODIES
from dovetail_cell import THRESHOLD
from ferry_cases import (SEED,SCENES,ROLE,PAIR,LIMIT,REST,TURN,CANCEL,audit,take,task,options,
                         goal,layout,group)
from ferry_world import Booth
from ferry_cell import start,move,HOLD
from keyway_cell import line

LOCK="1eeec530252b5b86ce9eb57d0c8f76dc5e43d2f406de7d815e2e2cfff6eedf3e"
PRIMARY="both"


def place(root,f,i):
    return root/("v2ferry"+f+str(i))


def plan(meta,ref):
    exam=audit()
    assert exam["deck"]==LOCK and ref["mode"]==PRIMARY
    return dict(parent=signature(meta),mode=PRIMARY,weights=ref["weights"],
          code={k:digest(Path(__file__).with_name(k+".py")) for k in (
              "ferry_cases","ferry_cell","ferry_world","ferry_run",
              "keyway_cell","keyway_world","keywayr_cell","galley_run","porthole_cell")},
          study=exam,retain=HOLD,threshold=THRESHOLD)


def same(a,b):
    x,s,u=a
    y,r,v=b
    assert np.array_equal(x,y) and np.array_equal(u,v)
    assert (s.kind,s.age,s.code)==(r.kind,r.age,r.code)
    for key in ("levels","contact","goal"):
        assert np.array_equal(getattr(s,key),getattr(r,key))
    for p,q in zip(s.pen,r.pen,strict=True):
        assert np.array_equal(p,q)
    assert state_distance(s.words.parent,r.words.parent)==0.
    assert torch.equal(s.words.links,r.words.links)


def check_hidden(actor,net,world,measured,st,old):
    # Change all scoring data after rendering. The controller gets only light.
    scene=replay(world)
    scene.case.update(grade=-130,phrase="false",plan=[9,7])
    scene.wish="changed"
    scene.changed=True
    px=scene.frame()
    assert np.array_equal(measured,px)
    same(old,move(actor,net,px,replay(st)))


def wave_entry(a,u,state):
    # The raw pressure in column 3 precedes the occlusion veto. There is no
    # external guard, goal correction or separate coordinate controller.
    return np.array([a[0],a[1],a[2],u[2],state.goal[0],state.goal[1],state.age],
                    dtype=np.float32)


def enact(actor,net,world,state,message,last,check):
    world.announce(message,test=last)
    motion=[]
    reloaded=0
    exposure=0
    hidden=0
    touch=0
    stamp=""
    heard=False
    charge=None
    recovered=0
    for t in range(LIMIT):
        px=world.frame()
        if not t:
            stamp=sha256(px.tobytes()).hexdigest()
            v=line(actor.w,px,68)
            heard=v is not None and np.array_equal(v,codes(message))
            # All alternative locations remain invisible at this decision.
            assert not np.any((px[103,:,0]==217)&(px[103,:,1]==155))
        measured=move(actor,net,px,state)
        a,q,u=measured
        if not t:
            assert not np.any(a)
            charge=digest_array(q.words.links) if q.words is not None else ""
            if check:
                check_hidden(actor,net,world,px,state,measured)
                hidden+=1
        if t==5 or (world.down and not touch) or (world.dropped and not recovered):
            same(measured,move(actor,net,px.copy(),replay(state)))
            reloaded+=1
            touch+=int(world.down)
            recovered+=int(bool(world.dropped))
        motion.append(wave_entry(a,u,q))
        exposure+=q.age>0
        state=q
        world.step(a)
        if world.done or world.withdrawn:
            if not world.down and state.code in (6,7):
                break
        elif (state.code or state.kind==2) and t+1>=REST and not world.down:
            break
    waves=np.stack(motion)
    return state,waves,dict(first_image=stamp,read=int(heard),proposal=state.kind,
        levels=state.levels.tolist(),letters=state.contact.tolist(),hidden=hidden,
        restarts=reloaded,press_restore=int(touch>0),drop_restore=int(recovered>0),
        decision=charge,retries=state.pen.retries,occluded=exposure,code=state.code,
        n=len(motion),signals=sha256(waves.tobytes()).hexdigest())


def reset_probe(state,donor):
    assert state.words is not None
    if donor is None:
        return state
    altered=state.words._replace(links=donor.clone())
    assert state_distance(state.words.parent,altered.parent)==0.
    return state._replace(words=altered)


def outcome(scene):
    return dict(selected=scene.selection,submitted=scene.send,echo=scene.text,keys=scene.typed,
        failure=scene.wrong_field,early=scene.early,held=int(scene.down),
        attempts=scene.attempts,missed=scene.missed,applied=scene.applied,
        released=int(scene.release is not None),extra=scene.double,drop=scene.dropped,
        pending=len(scene.pending),presses=[list(x) for x in scene.presses],events=scene.events,
        cancel=int(scene.withdrawn),done=int(scene.done),ticks=scene.time)


def trip(actor,net,atlas,panel,j,v,donor=None):
    # Only the examiner knows the schedule. Its announcements are visual input.
    desk=Booth(atlas,panel,j,v)
    st=start(actor)
    snapshots=[]
    tape=[]
    messages=task(panel,j)["texts"]
    old=None
    changed=False
    for ix,txt in enumerate(messages):
        last=ix+1==len(messages)
        if last and ix>0:
            old=st.words.links.clone()
            if v=="exchange" and donor is not None:
                st=reset_probe(st,donor)
                changed=True
        st,signals,rec=enact(actor,net,desk,st,txt,last,True)
        snapshots.append(rec)
        tape.append(signals)
        if not last and (st.kind!=2 or st.code or np.any(signals[:,:4]) or desk.withdrawn or desk.done):
            break
    doc=dict(panel=panel,j=j,view=v,lines=snapshots,outcome=outcome(desk),
        before="" if old is None else digest_array(old),intervened=int(changed),
        source=digest_array(donor) if changed else "")
    return doc,np.concatenate(tape),old


def store_np(f,y):
    if f.exists():
        with np.load(f,allow_pickle=False) as keep:
            assert set(keep.files)=={"actions","end"}
            for k,v in y.items():
                assert np.array_equal(v,keep[k])
        return
    buf=io.BytesIO()
    np.savez_compressed(buf,**y)
    atomic(f,lambda fp:fp.write_bytes(buf.getvalue()))


def panel_test(actor,net,atlas,panel,where,meta):
    target=where/(panel+".json")
    file=where/(panel+".npz")
    if target.exists():
        t=json.loads(target.read_bytes())
        assert t["config"]==signature(meta) and t["actions"]==digest(file)
        return
    begin=time.monotonic()
    traces=[]
    counts=[]
    rows=[]
    prior={}
    for v in ("normal","rotate","exchange","cancel","shift","twice","missing"):
        for j in take(panel):
            if v not in tuple(options(panel,j)):
                continue
            counterpart=(j//6)*6+(j%6+3)%6
            donor=prior.get(counterpart) if v=="exchange" else None
            rec,tape,last=trip(actor,net,atlas,panel,j,v,donor)
            if v=="normal" and last is not None:
                prior[j]=last
            traces.append(tape)
            counts.append(len(tape))
            rows.append(rec)
    a=np.concatenate(traces).astype("<f4")
    assert np.all(np.isfinite(a)) and a.shape==(sum(counts),7)
    store_np(file,dict(actions=a,end=np.cumsum(counts,dtype="<i8")))
    assert digest_array(vector(net))==meta["weights"]
    store(target,dict(config=signature(meta),panel=panel,rows=rows,
          actions=digest(file),seconds=time.monotonic()-begin))
    print(panel,len(rows),len(a),round(time.monotonic()-begin,1),flush=True)


@torch.no_grad()
def run(root,f,i):
    actor,atlas,proof=runner(root,f,i)
    previous=directory(root,f,i)
    cfg=json.loads((previous/"settings.json").read_bytes())
    width=sum(z.numel() for layer in actor.net.initial(1) for z in layer)
    assert cfg==setup(f,i,proof,width)
    net,record=restore(previous,PRIMARY,i,signature(cfg))
    meta=plan(cfg,record)
    dest=place(root,f,i)
    dest.mkdir(exist_ok=True)
    p=dest/"settings.json"
    if not p.exists():
        store(p,meta)
    assert json.loads(p.read_bytes())==meta
    for name in SCENES:
        panel_test(actor,net,atlas,name,dest,meta)
    receipt=dest/"result.json"
    body=dict(config=signature(meta),panels={n:digest(dest/(n+".json")) for n in SCENES})
    if receipt.exists():
        assert json.loads(receipt.read_bytes())==body
    else:
        store(receipt,body)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=BODIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    run(a.root,a.family,a.seed)
