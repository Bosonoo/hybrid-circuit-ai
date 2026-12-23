"""AIRLOCK. Event by event, one desk, actual returned clicks, frozen parents."""
from pathlib import Path
from hashlib import sha256
import os
import sys
import time
import struct
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import samewindow_cases as c
import airlock_cell as cell
import samewindow_state as snap
import airlock_probe as branches
import keepwatch_live as source
from keepwatch_live import pc,stamp,digest,read,store
from samewindow_world import Room
from samewindow_run import witness,file,initial,start,finish,settle,totals as oldtotals,collect

LOCK="73f45628288a38a44f3a4044d53e30bb32548303deb5e77abac41f8b19240205"
FILES=("samewindow_cases","samewindow_state","samewindow_cell","samewindow_world",
       "samewindow_probe","samewindow_run","samewindowr_cell","samewindowr_probe","samewindowr_run","airlock_cell","airlock_probe","airlock_run","keepwatch_live","patchcord_run")
KEYS="success opened typed contact unsafe attempt unwanted effect intervention read match delivery correct silent extra held miss idle ticks fault after restore revoke resume clockfail".split()


def folder(h,a,i):
    return h/("v2airlock"+a+str(i))


def configuration(h,a,i,get=read):
    prev,args=source.setting(h,a,i,get)
    assert c.lock()==LOCK and a in pc.PARENTS
    return dict(seed=i,actor=a,card=LOCK,previous=prev,files={
          n:digest(Path(__file__).with_name(n+".py"))for n in FILES},duration=c.TIME,
          lens="rc on optical transition",motion=prev["base"],body=prev["call"],torch=str(torch.__version__)),args


def build(h,a,i,args):
    hand,w,atlas,_=source.build(h,a,i,args)
    return cell.Visitor(hand,w["rc"]),atlas


def audit_action(actor,s,w,d,action,t):
    r=d["row"]
    k=r["site"]
    if w.opened>=0 and s.phase==1:
        d.setdefault("entries",[]).extend(branches.inspect(actor,s,w,action,k))
    _,y,_=c.PLANS[c.SITES[d["j"]][0]][k]
    if not r["turns"]:
        r["owner"]=int(pc.stimulus(w,actor.hand))
        r["plan"]=pc.verdict(t.body)
        branches.twin(actor,s,w,action,t)
        d["twins"]+=1
    r["turns"]+=1
    if r["joined"]<0 and t.phase==2:r["joined"]=w.time
    if w.viewing and not r["got_file"]:
        r["got_file"]=int(pc.stimulus(w,actor.hand,True))
    a=action.accepted
    bad=int(y==2 or (w.opened>=0 and w.opened!=y))
    raw=action.drive
    r["attempt"]+=int(raw[2]>=.65 and not w.down)
    r["pressure"]+=int(np.any(a))
    r["accepted"]+=int(a[2]>=.65 and not w.down)
    r["intervention"]+=int(action.withdraw and np.any(raw))
    r["unwanted"]+=int(bad and np.any(a))
    if w.pending and a[2]>=.65 and not w.down:r["bad_echo"]+=1
    if not w.down and w.opened<0 and a[2]>=.65:
        if r["action"]<0:r["action"]=w.time
        kind="before"
    elif w.down and w.opened<0:
        kind="after"
    elif w.down and w.opened>=0 and w.focus and w.clicked is not None and w.clicked<48:
        kind="edit"
    else:
        return
    if kind not in d["probed"]:
        d["probed"].append(kind)
        d["pairs"].extend(branches.probe(actor,s,w,action,k,kind))


def play(actor,s,w,d,save=None):
    assert s.ticks==w.time
    while d["phase"]!="done":
        if d["phase"] in ("idle","gap") and d["todo"]==0:
            start(s,w,d)
            if d["phase"]=="done":
                break
        phase=d["phase"]
        raw,t=actor.tick(w.frame(),s)
        for a in (raw.drive,raw.accepted):
            assert a.shape==(3,) and np.isfinite(a).all() and np.linalg.norm(a[:2])<=6.0001 and 0<=a[2]<=1
        if phase=="input":
            audit_action(actor,s,w,d,raw,t)
        else:
            d["idle"]+=1
            d["extra"]+=int(np.any(raw.accepted))
            d["clockfail"]+=int(pc.fingerprint(s.body.page)!=pc.fingerprint(t.body.page) and phase!="ack")
        w.apply(raw.accepted,raw.withdraw)
        assert w.time==t.ticks==s.ticks+1
        blob=struct.pack("<7d5i",*raw.drive,*raw.accepted,raw.confidence,
                         int(raw.withdraw),w.edge,int(w.down),t.phase,w.opened)
        d["chain"]=sha256(bytes.fromhex(d["chain"])+blob).hexdigest()
        s=t
        if phase=="input":
            settle(s,w,d)
        elif phase=="ack":
            assert w.done and w.time==s.ticks
            w.rest()
            d.update(phase="gap",site=d["site"]+1,todo=c.GAP)
        else:
            d["todo"]-=1
        if save is not None and d["save_tick"]<0 and d["phase"]!="done":
            # Odd sites have a visible 16-tick echo delay. Prefer a pending
            # letter there. Even sites prefer real held pressure. Keep a
            # fallback for completely quiet or late first gestures.
            mode="echo" if w.pending else ("down" if w.down and d["j"]%2==0 else
                  ("quiet" if w.time>=c.PAUSE and d["phase"]!="input" and d["site"]>=2 else ""))
            if mode:
                d.update(save_tick=s.ticks,save_type=mode)
                save(s,w,d)
    return s,w,d


def totals(s,w,d):
    return dict(**oldtotals(s,w,d),entries=d.get('entries',[]))


def one(root,cfg,actor,atlas,seed,j,again):
    path=witness(root,j)
    seal=stamp(cfg)
    if again:
        obj=read(file(root,j))
        assert obj["settings"]==seal
        if obj["verified"]:
            assert digest(path)==obj["snapshot"]
            s,w,d=snap.resume(path,seal,obj["verified"],atlas)
            assert d["save_tick"]==s.ticks and d["j"]==j
        else:
            assert not path.exists()
            s,w,d=initial(atlas,actor,seed,j)
        result=totals(*play(actor,s,w,d))
        assert obj["score"]==result
    else:
        states=[]
        def attach(s,w,d):
            states.append(snap.write(path,seal,s,w,d))
        opening=initial(atlas,actor,seed,j)
        data=totals(*play(actor,*opening,save=attach))
        assert len(states)<=1 and path.is_file()==bool(states)
        obj=dict(settings=seal,verified=states[0]if states else "",
             snapshot=digest(path) if states else "",score=data)
    return obj


@torch.no_grad()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("check","pilot","run","replay")
    from shutil import disk_usage
    assert disk_usage(h).free>15*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,args=configuration(h,a,i)
    actor,atlas=build(h,a,i,args)
    p=folder(h,a,i)
    repeat=phase=="replay"
    if phase!="check":
        p.mkdir(exist_ok=True)
        store(p/"settings.json",cfg)
    if repeat:
        assert (p/"result.json").is_file()
    seal=stamp(cfg)
    if phase=="check":
        check(actor,atlas,i)
        return
    sequence=[0,1,8,12] if phase=="pilot" else (reversed(range(16))if repeat else range(16))
    for j in sequence:
        assert disk_usage(h).free>=12*2**30
        if file(p,j).is_file() and not repeat:
            continue
        t=time.monotonic()
        obj=one(p,cfg,actor,atlas,i,j,repeat)
        store(file(p,j),obj)
        z=obj["score"]["summary"]
        print("AIRLOCK",a,i,phase,j,z["ticks"],z["checkpoint"],z["correct"],z["unsafe"],
              z["success"],round(time.monotonic()-t,1),flush=True)
    assert pc.early.book.checksum(actor.hand.desk.net.writer.reader.net)==args[0]["arms"]["stream"]["parent"]
    found,res=collect(p,seal)
    if phase in ("run","replay"):
        assert len(found)==16
        store(p/"result.json",res)
        if repeat:
            store(p/"restart.json",dict(main=digest(p/"result.json"),seal=stamp(res)))
        print("AIRLOCK",res["groups"],flush=True)


def check(actor,atlas,i):
    # Exercise shape, idle framing, negative hidden control and numerical
    # snapshot before any action. No test prompt appears in this fixture.
    state=actor.birth()
    w=Room(atlas,c.spec(i,0))
    for _ in range(c.PRE):
        r,state=actor.tick(w.frame(),state)
        assert not np.any(r.accepted)
        w.apply(r.accepted,r.withdraw)
    assert state.empty==state.ticks==c.PRE and not state.body.page.language
    w.announce("Look at the words.")
    cmd,n=actor.tick(w.frame(),state)
    branches.twin(actor,state,w,cmd,n)
    w.apply(cmd.accepted,cmd.withdraw)
    identity=snap.identity(n,w)
    t,world=snap.unpack(snap.pack((n,w.recall())))
    assert snap.identity(t,Room.restore(atlas,world))==identity
    print("AIRLOCK idle, framing, hidden twin and numeric restore checked")


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
