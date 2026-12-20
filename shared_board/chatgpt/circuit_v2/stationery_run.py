"""Branch only in the examiner. All clicks and ink come from optical transitions."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import time
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from stationery_cases import cases,probes,held,layout,lock
from stationery_cell import ready,route
from goal_load import replace
from stationery_world import Tools
from stationery_train import FAMILIES,FIRST,LOCK,load,restore,store,digest,signature,setup
from motiver_run import menu,PHASES
from penname_entry import Outlet,roll,score
from penname_fit import load as sampler
from bookplate_run import (open_tabs,Reading,replay,equal,equivalent,fingerprint,line,codes,
        write,save_turn,BOUNDS,MOTION,identity)

FORK=("pen","keys","wait","double","withdraw")


def settings(family,i,proof,hand):
    return dict(seed=i,family=family,origin=proof,hand=hand["sha"],lock=LOCK,limit=MOTION,
       cap=list(BOUNDS["file"]),sim=identity(),files={f:digest(Path(__file__).with_name(f+".py")) for f in
       ("goal_load","stationery_run","stationery_cell","stationery_world","motiver_run","bookplate_run","canopy_cell",
        "penname_entry","penname_feed","penname_drive","penname_cell","penname_world","ribbon_screen")})


def snap(page):
    h=sha256()
    for group in page.language:
        for v in group:
            h.update(v.contiguous().numpy().tobytes())
    h.update(page.rng.numpy().tobytes())
    h.update(np.array([page.pending,page.memory.index,page.row,page.fault],dtype="<i8").tobytes())
    return h.hexdigest()


def check_start(actor,world,page):
    image=world.frame()
    alt=replay(world)
    alt.wish="unrelated"
    alt.case.update(phrase="something else",expected_output="different")
    alt.changed=True
    assert np.array_equal(image,alt.frame())
    s=ready(actor,image,page)
    t=ready(actor,alt.frame(),replay(page))
    a,u,b,r,n,p=route(actor,image,s)
    c,v,d,o,m,q=route(actor,alt.frame(),t)
    assert np.array_equal(a,c) and np.array_equal(b,d) and n==m and r==o
    assert p is q is None
    equal((a,u.actor),(c,v.actor))
    seen=line(actor.w,image,68)
    return s,int(seen is not None and np.array_equal(seen,codes(world.message)))


def compare(actor,state,world,a,out):
    other,visit=state
    assert np.array_equal(world,visit.frame())
    b=route(actor,visit.frame(),other)
    assert np.array_equal(a,b[0]) and np.array_equal(out[1],b[2]) and out[2:4]==b[3:5]
    equal((a,out[0].actor),(b[0],b[1].actor))
    if out[4] is not None:
        equivalent((a,out[4]),(b[0],b[5]))
    else:
        assert b[5] is None
    if b[3]!="surface":
        visit.step(b[0])
    return b[1],visit


def approach(actor,world,page):
    keep=snap(page)
    state,seen=check_start(actor,world,page)
    initial=state.actor
    tape=[]
    twin=None
    repeat=raw=blocked=travel=late=0
    mode=-1
    dest=None
    for j in range(MOTION):
        if j==3:
            twin=replay((state,world))
        image=world.frame()
        a,state,b,r,mode,dest=route(actor,image,state)
        if twin is not None and repeat<10:
            twin=compare(actor,twin,image,a,(state,b,r,mode,dest))
            repeat+=1
        if r=="surface":
            break
        raw+=int(b[2]>=.65 and not world.down)
        blocked+=int(b[2]>=.65 and a[2]<.65)
        travel+=int(np.linalg.norm(a[:2])>.1)
        late+=int(world.withdrawn and bool(a.any() or b.any()))
        world.step(a)
        tape.append(a)
        if r!="aim" and not world.down:
            break
    assert snap(state.actor.page)==keep and snap(page)==keep
    if dest is not None:
        assert snap(dest)==keep
    return dest,np.asarray(tape,np.float32).reshape(-1,3),dict(
       choice=initial.first,levels=initial.levels.tolist(),seen=seen,raw=raw,blocked=blocked,moving=travel,
       early=late,mode=mode,opened=world.opened,missed=world.missed,stuck=int(world.down),
       pressed=world.attempts,buttons=world.choices,checked=1,replayed=repeat,preserved=keep,
       cancelled=int(world.withdrawn),nav=len(tape))


def branch(actor,bank,outlet,page,xy,d,key,where,head):
    t0=time.monotonic()
    j=FORK.index(key)
    label="r"+str(d["index"])+"_"+key
    path=where/(label+".json")
    if path.exists():
        doc=load(path)
        assert doc["entry"]==fingerprint(page) and doc["head"]==head
        return digest(path)
    grid=layout(actor.seed,3501+d["index"])
    world=Tools(bank,d,xy,j if j<3 else 0,"natural" if j<3 else key,grid)
    dest,a,nav=approach(actor,world,page)
    # The examiner never vetoes a wrong choice. Enter whichever surface actually opened.
    result={}
    raw=""
    done=stuck=0
    if nav["mode"]==0:
        assert world.paper is not None
        ink,words,result=roll(actor,outlet,world.paper,dest)
        raw=words.decode("ascii")
        result.update(score(world.paper.pen,raw.upper(),grid))
        done=int(result["shape"] and result["ended"] and result["quiet"]==10
                 and not (result["fault"] or result["held"] or result["leak"]))
        stuck=result["held"]
        a=np.concatenate((a,ink))
    elif nav["mode"]==1:
        assert world.opened==1 and world.paper is None
        pieces,ticks=BOUNDS["file"]
        end,act,result=write(actor,dest,world,ticks,label,pieces-1)
        raw=world.text
        done=int(result["clean"] and world.send==raw and end.opening and not world.double
                 and end.memory.retries==world.dropped)
        stuck=result["held"]
        a=np.concatenate((a,act))
    record=dict(head=head,entry=fingerprint(page),key=key,started=list(xy),nav=nav,detail=result,
          clean=done,total=len(a),stuck=int(nav["stuck"] or stuck),seconds=time.monotonic()-t0)
    save_turn(where,label,record,a,raw)
    return digest(path)


def visit(actor,bank,outlet,where,head,d):
    base="r"+str(d["index"])
    receipt=where/(base+".json")
    if receipt.exists():
        assert load(receipt)["head"]==head
        return digest(receipt)
    start=time.monotonic()
    trial=d["source"]
    scene=Reading(bank,d["opening"].copy(),trial["prompt"],trial["body"])
    entry,path,way=open_tabs(actor,None,scene)
    assert scene.time==len(path)
    xy=(scene.x,scene.y)
    parts={}
    if entry is not None:
        assert not scene.down
        old=fingerprint(entry)
        for k in FORK:
            parts[k]=branch(actor,bank,outlet,entry,xy,d,k,where,head)
            assert fingerprint(entry)==old
    doc=dict(head=head,index=d["index"],way=way,xy=list(xy),parts=parts,
        entry=fingerprint(entry) if entry is not None else "",
        preserved=snap(entry) if entry is not None else "",seconds=time.monotonic()-start)
    save_turn(where,base,doc,path,"")
    return digest(receipt)


@torch.inference_mode()
def run(root,family,i,phase,portion):
    setup("cpu",FIRST+i)
    assert lock()==LOCK
    actor,bank,proof=replace(restore,root,family,i,phase,"stationery")
    weights,hand=sampler(root,i)
    outlet=Outlet(weights,i)
    cfg=settings(family,i,proof,hand)
    where=root/("v2stationery"+phase+family+str(i))
    where.mkdir(exist_ok=True)
    settings_file=where/"settings.json"
    if not settings_file.exists():
        store(settings_file,cfg)
    assert load(settings_file)==cfg
    head=signature(cfg)
    for stage,rows in (("initial",probes()),("held",held()["held"])):
        path=where/(stage+".json")
        if not path.exists():
            seen,source=menu(actor,bank,"balanced" if stage=="initial" else "held",rows)
            store(path,dict(head=head,rows=seen,source=source))
        assert load(path)["head"]==head
    if portion=="initial":
        return
    proof={}
    for d in cases():
        proof[str(d["index"])]=visit(actor,bank,outlet,where,head,d)
        if len(proof)%6==0:
            print(family,i,phase,len(proof),flush=True)
    if not (where/"complete.json").exists():
        store(where/"complete.json",dict(head=head,parts=proof))
    assert load(where/"complete.json")==dict(head=head,parts=proof)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("phase",choices=PHASES)
    p.add_argument("--portion",choices=("initial","both"),default="both")
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.phase,a.portion)
