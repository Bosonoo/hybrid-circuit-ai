"""SHIPMATE. HOMEPORT examiner extended with 33 trace values and inspection currents."""
from pathlib import Path
import sys
import struct
from hashlib import sha256
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storymark_turn as prior
import shipmate_cell as actor
from scrollback_world import Desk
from storymark_turn import (live,w,world,panel,packed,original,LIMIT,SETTLE,read_ink,r,INK,
                              restore,code)

BROWSE=880


def checkpoint(state,p,atlas,reverse):
    arr=packed(state.person,p,[])
    t=state.search
    arr.update(n_volts=t.volts.copy(),n_watch=np.array([t.stamp,t.target],"<i4"))
    extra(state,arr)
    stamp=original.stamp(arr)
    if reverse:
        f=actor.c.Track(arr.pop("n_volts"),*map(int,arr.pop("n_watch")))
        saved=pop_extra(arr)
        s,env,history=restore(arr,atlas)
        b=Desk.rebuild(env.transfer(),atlas)
        assert not history and np.array_equal(b.frame(),p.frame())
        state,p=actor.State(s,f,*saved),b
        assert checkpoint(state,p,atlas,False)[0]==stamp
    return stamp,state,p


def runturn(net,track,p,atlas,cancel=False,reverse=False):
    s=track.person
    full=checkpoint(track,p,atlas,False)[0]
    flips=0
    steps=[]
    records=[]
    latent=""
    seen_held=""
    view=panel(atlas,p)
    initial=s.core
    before=original.stamp(packed(s,p,[]))
    start=p.time
    trace=sha256()
    idle=motion=pressure=active=tail=0
    issued=[]
    last=0
    mark=0
    limit=LIMIT
    reason="time"
    interruption=after=0
    earlier=None
    release=-1
    proof=""
    seen=None
    ink_end=-1
    for j in range(LIMIT):
        rgb=p.frame()
        a,track,item,info=actor.tick(net,rgb,track,view)
        s=track.person
        if info is not None:
            read=info.pop("read")
            info.update(tick=j,stamp=track.search.stamp,before=flips,len=len(p.leaf),
                observed=w.stamp(read),content=w.stamp(p.leaf),exact=int(read==p.leaf),
                tag=code(track.search.volts.tolist()))
            records.append(info)
        c=s.core
        x=c.working
        if not j:
            seen=item
            first=a.tolist()
            called=s.mode
            choice=s.decision.tolist()
            current=s.current.tolist()
            if s.mode in (2,3,4):limit=BROWSE
            if item is not None and x.speech is not None:
                v=x.speech.detected[0]
                source=v[live.older.ORIGINAL:live.older.SPLIT].tolist()
            else:source=[]
        else:assert item is None
        if x.proposals>last:
            assert x.proposals==last+1
            issued.append(x.code)
            last=x.proposals
        motion+=int(np.any(a[:2]))
        pressure+=int(a[2]>=.65)
        active+=int(a.any())
        idle=0 if a.any()else idle+1
        if ink_end>=0:tail+=int(a.any())
        paper=p.sheet is not None
        p.step(a)
        if p.edge:steps.append([j+1,p.edge,int(paper),p.applied])
        if p.down and not paper and not seen_held and s.mode in (3,4,5):
            seen_held,track,p=checkpoint(track,p,atlas,reverse)
            s=track.person
        if flips!=len(p.flips):
            assert flips+1==len(p.flips)
            flips+=1
            if not latent:
                latent,track,p=checkpoint(track,p,atlas,reverse)
                s=track.person
            view=panel(atlas,p)
        assert p.time==s.core.elapsed
        trace.update(struct.pack("<dddffiiii",*a,p.x,p.y,p.edge,p.typed,x.code,s.pen.age))
        if not j and item is None:assert not a.any()
        if p.sheet is not None:
            phase=p.sheet.n
            if not phase:limit=p.time-start+INK
            if p.down and not proof:
                proof,track,p=checkpoint(track,p,atlas,reverse)
                s=track.person
            if cancel and p.down and not interruption:
                interruption=p.time-start
                earlier=p.sheet.pen.copy()
                p.sheet.cancel()
            elif interruption:
                after+=int(a.any())
                if release<0 and not p.down:release=p.time-start-interruption
            if s.pen.age==live.picture.BEATS or s.pen.failed:
                if ink_end<0:ink_end=phase
                if phase-ink_end>=SETTLE:
                    reason="interrupted" if s.pen.failed else "ink"
                    break
        elif p.done:
            mark+=1
            if mark>=SETTLE:
                reason="sent"
                break
        if idle>=world.IDLE and not p.pending and not p.down:
            reason="still"
            break
        if j+1>=limit:break
    work=s.core.working
    if p.submit:
        assert np.array_equal(net.contacts.end(s.words),net.contacts.eyes(p.send))
        assert torch.equal(work.speech.detected[0,live.older.SPLIT:],live.older.trace(p.send))
    exact=prior.actor.equal(seen,net.sensor.encode(p.message))if seen is not None else False
    ink=read_ink(p,s,interruption,after,tail)
    ink["image"]=[list(pt)for pt in ink["image"]]
    ink["released"]=release
    ink["extra"]=0 if earlier is None else len(p.sheet.pen-earlier)
    ink["snapshot"]=proof
    ink["acquire"]=p.opened-start if p.opened else -1
    out=dict(reason=reason,actions=trace.hexdigest(),elapsed=p.time-start,first=first,pressed=pressure,
       active=active,motion=motion,edge=c.arrivals-initial.arrivals,accepted=c.understood-initial.understood,
       cut=c.declines-initial.declines,visible=int(exact),target=w.stamp(p.message),heard=r.signal(seen),
       blocked=work.invalid,before=before,after=original.stamp(packed(s,p,[])),issued=issued,check={},
       unlock=0,issue=work.issue,text=p.text,sent=p.send,held=int(p.down),applied=p.applied,
       attempts=p.attempts,typed=p.typed,missing=p.missed,dropped=p.dropped,fields=p.wrong_field,
       submitted=p.submit,waiting=len(p.pending),doubled=p.double,retries=work.pen.retries,
       seen=work.pen.index,decision=choice,current=current,mode=called,ink=ink,route="look",records=records,steps=steps,flips=p.flips,browse=seen_held,
       changed=latent,final=s.mode,focus=p.focus,heldsearch=track.search.target,
       tail=code(track.search.volts.tolist()),
       visual=source,chart=w.stamp(p.leaf),size=len(p.leaf),known=code(net.contacts.end(s.words).tolist()))
    work=s.core.working
    view=work.speech
    out.update(full=full,result=checkpoint(track,p,atlas,False)[0],
              goals=code(track.person.decision.tolist()),effect=code(sorted(p.sheet.pen))if p.sheet else "",
              pulse=code(view.author[0,:actor.prev.b.RANK].tolist())if view is not None else "",
              fraction=float(view.author[0,actor.prev.b.RANK])if view is not None else 0.,
              signal=code(view.detected[0,3:actor.older.ORIGINAL].tolist())if view is not None else "",
              state=0 if view is None else view.author.numel())
    out.update(seek=track.desire,tested=track.checked,agreed=track.agreed,took=track.took,
              previous=code(track.prior.tolist()),flag=track.stamp,backup_count=int(256*track.prior[-1]))
    return track,p,out


def between(net,t,p,atlas,cfg,msg,buttons=True):
    # The simulator keeps the ordinary submitted pages in order. There
    # is no examiner-side search or replacement of a missing submission.
    prior_pages=([p.send]if p.submit else [])+p.books
    p.active=False
    p.changed=True
    content=t.person.core.working.speech
    before=r.fingerprint(content)if content is not None else ""
    for _ in range(world.GAP):
        a,t,item,_=actor.tick(net,p.frame(),t,None)
        assert not a.any()and item is None
        p.step(a)
    if before:assert r.fingerprint(t.person.core.working.speech)==before
    assert not t.person.core.previous and p.time==t.person.core.elapsed
    p.post(atlas,cfg,msg)
    p.show(prior_pages,buttons)
    return t,p


def store(t,p):
    arr=packed(t.person,p,[])
    arr.update(n_volts=t.search.volts.copy(),n_watch=np.array([t.search.stamp,t.search.target],"<i4"))
    extra(t,arr)
    return arr


def recover(arr,atlas):
    x={k:v.copy()for k,v in arr.items()}
    f=actor.c.Track(x.pop("n_volts"),*map(int,x.pop("n_watch")))
    saved=pop_extra(x)
    s,env,history=restore(x,atlas)
    p=Desk.rebuild(env.transfer(),atlas)
    assert not history
    t=actor.State(s,f,*saved)
    assert original.stamp(store(t,p))==original.stamp(arr)
    return t,p


def extra(state,arr):
    arr.update(previous_confirmed=state.prior.copy(),inspection=state.live.copy(),
               lookup=np.array([state.stamp,state.checked,state.agreed,state.took],"<i4"),
               offer=np.array([state.desire],"<f8"))


def pop_extra(arr):
    old=arr.pop("previous_confirmed")
    vt=arr.pop("inspection")
    stamp,checked,same,took=map(int,arr.pop("lookup"))
    return old,vt,stamp,float(arr.pop("offer")[0]),checked,same,took
