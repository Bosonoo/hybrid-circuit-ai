"""One ordinary owner turn at the simulated desk. Capture actual effects."""
from pathlib import Path
import struct
from hashlib import sha256
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymark_port import (live,w,desk,page,Desk,gap,restore,packed,original,post,panel,
                   retrieve,np,torch,os,r,world,site,scripts as base_scripts,trials,room,actor,ARMS)
import storymark_cases as cases
from linocut_run import grade,code
from linocut_totals import ok

ACQUIRE=220
INK=502
SETTLE=12
LIMIT=world.LIMIT


def scripts():
    return {**base_scripts(),**{n:w.digest(Path(__file__).with_name(n+".py"))
                                for n in ("storymark_turn","linocut_totals")}}


def read_ink(p,s,cut,after,tail):
    sheet=p.sheet
    points=set()if sheet is None else sheet.pen
    n=0 if sheet is None else sheet.presses
    report=dict(opened=int(sheet is not None),points=code(sorted(points)),marks=len(points),
       cut=int(cut>0),cut_hold=cut,after=after,tail=tail,presses=n,down=int(p.down),age=s.pen.age,
       prepare=s.pen.prepare,issue=s.pen.failed,late=tail)
    report["grades"]=[grade(points,i,p.frame_at)for i in range(12)]
    report["right"]=[ok({**v,**report})for v in report["grades"]]
    report["image"]=sorted(points)
    return report


def turn(net,s,p,atlas,route="carry",cancel=False,reverse=False):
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
        a,s,item=live.tick(net,rgb,s,pane=view,route=route)
        c=s.core
        x=c.working
        if not j:
            seen=item
            first=a.tolist()
            called=s.mode
            choice=s.decision.tolist()
            current=s.current.tolist()
            if s.mode==2:limit=ACQUIRE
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
        p.step(a)
        assert p.time==s.core.elapsed
        trace.update(struct.pack("<dddffiiii",*a,p.x,p.y,p.edge,p.typed,x.code,s.pen.age))
        if not j and item is None:assert not a.any()
        if p.sheet is not None:
            phase=p.sheet.n
            if not phase:limit=p.time-start+INK
            if p.down and not proof:
                stored=packed(s,p,[])
                proof=original.stamp(stored)
                if reverse:
                    u,q,_=restore(stored,atlas)
                    assert np.array_equal(q.frame(),p.frame())
                    s,p=u,q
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
    exact=actor.equal(seen,net.sensor.encode(p.message))if seen is not None else False
    ink=read_ink(p,s,interruption,after,tail)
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
       seen=work.pen.index,decision=choice,current=current,mode=called,ink=ink,route=route,
       visual=source,chart=w.stamp(p.leaf),size=len(p.leaf),known=code(net.contacts.end(s.words).tolist()))
    return s,p,out


def ready(s,p):
    return not(p.down or p.pending)


def brief(j,x):
    print("turn",j,x["elapsed"],x["mode"],x["reason"],x["issue"],x["submitted"],
          x["seen"],x["attempts"],x["ink"]["marks"],flush=True)


def fork(net,pair,atlas,face,task,reverse=False,talk=False):
    s=live.initial(net,pair)
    p=Desk(atlas,*page(atlas,face,task,0))
    log=[]
    for j in range(3):
        if j:
            if not ready(s,p):break
            s=gap(net,s,p)
            post(p,atlas,*page(atlas,face,task,j))
        s,p,z=turn(net,s,p,atlas,reverse=reverse)
        log.append(z)
        if talk:brief(j,z)
    return s,p,log


def follow(net,s,p,atlas,face,task,msg,route="carry",cancel=False,reverse=False,view="own"):
    assert view in ("own","none")
    z=gap(net,s,p)
    cfg,_=page(atlas,face,task,3)
    post(p,atlas,cfg,msg)
    if view=="none":p.leaf=""
    return turn(net,z,p,atlas,route,cancel,reverse)


def smoke(h,i,a,group,j):
    net,pair,receipt=retrieve(h,i,a)
    atlas,_=desk.surface.atlas(h)
    face=receipt["face"]
    task=trials.panels(group)[j]
    s,p,log=fork(net,pair,atlas,face,task,False,True)
    saved=packed(s,p,log)
    if ready(s,p):
        req,hold,ask=cases.prompts(group,j)
        for msg,cut in ((req,False),(hold,False),(req,True),(ask,False)):
            u,q,t=restore(saved,atlas)
            u,q,y=follow(net,u,q,atlas,face,task,msg,cancel=cut,reverse=True)
            brief(3,y)
            if msg==req and not cut and ready(u,q):
                u,q,y=follow(net,u,q,atlas,face,task,ask)
                brief(4,y)


if __name__=="__main__":
    h,i,a=Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3]
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():smoke(h,i,a,sys.argv[4],int(sys.argv[5]))
