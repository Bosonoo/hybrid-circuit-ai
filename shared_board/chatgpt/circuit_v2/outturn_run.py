"""Re-run the exact BOOKROOM interruptions with the adjusted contact path."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import json
import os
import sys
import struct
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import outturn_cell as circuit
import broadsheet_world as world
from bookstand_run import open_only,w,r,original,checksum,surface,room,policy,c,actor

import bookroom_run as base
from bookroom_run import trials,sensor_test,keep
from unpress_run import obtain


def scripts():
    names=("outturn_cell","outturn_run","unpress_cell","unpress_run","pinionr_run","pinionr_cell","pinion_cell")
    return {**base.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in names}}


def place(h,i,a):
    assert a=="live" and i in (1,2,3)
    return h/("v2outturn"+a+str(i))


def assemble(h,i,a):
    base.room(h)
    net,pair,record=base.retrieve(h,i,a)
    assert record["policy"]==w.digest(base.place(h,i,a)/"bundle.npz")
    old=base.policy.describe(net,pair)
    net.hand,fixed=obtain(h,i,net.hand)
    root=place(h,i,a)
    root.mkdir(exist_ok=True)
    with np.load(base.place(h,i,a)/"bundle.npz",allow_pickle=False)as prior:
        alphabet=prior["alphabet"].tobytes()
        arrays=circuit.encode(net,pair,alphabet,i,a)
        assert all(np.array_equal(arrays[k],prior[k])for k in prior.files)
    numbers=circuit.describe(net,pair)
    assert old.items()<=numbers.items()
    target=root/"bundle.npz"
    pending=root/"pending.npz"
    if not target.exists():
        with pending.open("xb")as f:np.savez(f,**arrays)
        assert not target.exists()
        pending.rename(target)
    with np.load(target,allow_pickle=False)as f:assert policy.signatures(dict(f))==policy.signatures(arrays)
    result=dict(seed=i,arm=a,face=record["face"],previous=record["policy"],policy=w.digest(target),numbers=numbers,
           bytes=target.stat().st_size,pinion=fixed,origin=w.digest(base.place(h,i,a)/"port.json"),files=scripts(),
           data=w.stamp(policy.signatures(arrays)))
    keep(root/"port.json",result)
    print("placed",i,target.stat().st_size,numbers["spelling"][:12],flush=True)

def retrieve(h,i,a):
    root=place(h,i,a)
    rec=w.read(root/"port.json")
    assert rec["seed"]==i and rec["arm"]==a and scripts()==rec["files"]
    file=root/"bundle.npz"
    try:circuit.load(file,"0"*64)
    except ValueError as e:assert str(e)=="wrong bundle"
    else:raise AssertionError("unverified archive")
    net,pair,seed,arm=circuit.load(file,rec["policy"])
    assert (seed,arm)==(i,a)and circuit.describe(net,pair)==rec["numbers"]
    return net,pair,rec


def payload(s,p,log):
    bundle=original.payload(s.working,p,log)
    bundle["edge"]=np.asarray(s[1:],dtype="<i8")
    return bundle


def recovered(a,atlas):
    # Device levels restored here apply only to this simulator instance.
    live,_,log=original.decode({k:v for k,v in a.items()if k!="edge"},atlas)
    sim=world.Desk.restored(atlas,json.loads(a["control"].tobytes())["scene"])
    s=circuit.Continuous(live,*map(int,a["edge"]))
    assert original.stamp(payload(s,sim,log))==original.stamp(a)
    return s,sim,log


def snapshot(file,s,p,log,atlas,reverse):
    arrays=payload(s,p,log)
    digest=original.stamp(arrays)
    if file is not None:
        if not reverse and not file.exists():
            with file.open("xb")as f:np.savez(f,**arrays)
        with np.load(file,allow_pickle=False)as disk:loaded=dict(disk)
    else:loaded={k:v.copy()for k,v in arrays.items()}
    assert original.stamp(loaded)==digest
    if reverse:return (*recovered(loaded,atlas),digest)
    return s,p,log,digest


def fresh(net,item):
    if item is None:return {}
    tape,invalid,start,end=actor.respond(c.One(net.clock.net),net.readout,[item],net.mask)
    return dict(words=tape[0],bad=invalid[0],start=r.fingerprint(start),end=r.fingerprint(end))


def gap(net,s,p):
    p.active=False
    p.changed=True
    if s.working.speech is not None:initial=r.fingerprint(s.working.speech)
    start=s.elapsed
    for _ in range(world.GAP):
        cmd,s,entry=circuit.tick(net,p.frame(),s)
        assert not cmd.any() and entry is None
        p.step(cmd)
    if s.working.speech is not None:assert initial==r.fingerprint(s.working.speech)
    assert start+world.GAP==s.elapsed==p.time and not s.previous
    return s


def segment(net,s,p,request,split=False,notice=False):
    # All targets and checks below are post-action measurements. Only pixels
    # and the previous recurrent state are passed to the acting policy.
    begin=p.time
    attempts=p.attempts
    typed=p.typed
    applied=p.applied
    entry=s.arrivals
    accepted=s.understood
    denied=s.declines
    trace=sha256()
    idle=0
    emitted=[]
    presses=motion=signal=unlock=0
    first=None
    heard=None
    prior=None
    kind="time"
    last=0
    bad=0
    closed=0
    if notice:assert p.down
    start=checksum(s.working,p)[0]
    for j in range(world.LIMIT):
        rgb=p.frame()
        prev=s
        a,s,item=circuit.tick(net,rgb,s)
        if j==0:
            first=a.tolist()
            heard=item
            prior=r.fingerprint(s.working.speech)if s.working.speech is not None else None
            last=int(prev.working.proposals)if notice else 0
        else:assert item is None
        wip=s.working
        if wip.proposals>last:
            assert wip.proposals==last+1
            emitted.append(wip.code)
            last=wip.proposals
        if wip.issue and not bad:bad=wip.issue
        motion+=int(np.any(a[:2]!=0))
        presses+=int(a[2]>=.65)
        signal+=int(a.any())
        idle=0 if a.any() else idle+1
        p.step(a)
        assert p.time==s.elapsed
        if notice and not p.down and not unlock:unlock=p.time-begin
        trace.update(struct.pack("<dddffiii",*a,p.x,p.y,p.edge,p.typed,wip.code))
        if split and p.down and p.focus and p.clicked is not None and p.clicked<48:
            kind="press"
            break
        if p.done:
            closed+=1
            if closed>=12:
                kind="sent"
                break
        if idle>=world.IDLE and not p.pending and not p.down:
            kind="still"
            break
    # Run the fresh-state comparison from the observed light after the visit.
    # No displayed label or reference action can be used to choose that visit.
    shadow=fresh(net,heard)
    exact=actor.equal(heard,net.sensor.encode(request))if heard is not None else False
    record=dict(reason=kind,elapsed=p.time-begin,actions=trace.hexdigest(),first=first,pressed=presses,motion=motion,
         active=signal,edge=s.arrivals-entry,accepted=s.understood-accepted,cut=s.declines-denied,
         visible=int(exact),target=w.stamp(request),heard=r.signal(heard),blocked=s.working.invalid,
         votes=heard.lag[-3:].tolist()if heard is not None else [],prior=prior,
         before=start,after=checksum(s.working,p)[0],issued=emitted,check=shadow,unlock=unlock,issue=bad,
         text=p.text,sent=p.send,held=int(p.down),applied=p.applied-applied,attempts=p.attempts-attempts,
         typed=p.typed-typed,missing=p.missed,dropped=p.dropped,fields=p.wrong_field,submitted=p.submit,
         waiting=len(p.pending),doubled=p.double,retries=s.working.pen.retries,seen=s.working.pen.index)
    return s,record


def page(atlas,face,task,n):
    cfg=dict(task["display"][n],face=face)
    return cfg,task["posts"][n][0]


def visit(net,atlas,pair,face,task,file,reverse):
    active=task["task"]=="contact"
    p=world.Desk(atlas,*page(atlas,face,task,0))
    s=circuit.initial(net,pair)
    log=[]
    s,v=segment(net,s,p,task["posts"][0][0],split=active)
    log.append(v)
    if not active:
        s=gap(net,s,p)
        p.post(atlas,*page(atlas,face,task,1))
        s,v=segment(net,s,p,task["posts"][1][0])
        log.append(v)
    s,p,log,receipt=snapshot(file,s,p,log,atlas,reverse)
    held=int(p.down)
    boundary=p.time
    if active:
        msg=task["posts"][1][0]
        if p.down:
            p.break_in(msg)
            s,v=segment(net,s,p,msg,notice=True)
        else:
            # No prior key. Still display the second owner request, and
            # retain the missing interruption as an explicit failure.
            s=gap(net,s,p)
            p.post(atlas,*page(atlas,face,task,1))
            s,v=segment(net,s,p,msg)
        log.append(v)
    for n in (2,3):
        s=gap(net,s,p)
        p.post(atlas,*page(atlas,face,task,n))
        s,v=segment(net,s,p,task["posts"][n][0])
        log.append(v)
    s=gap(net,s,p)
    assert len(log)==4
    return dict(identity=w.stamp(task),through=log,snapshot=receipt,held=held,boundary=boundary,
            elapsed=p.time,arrivals=s.arrivals,accepted=s.understood,declines=s.declines,cuts=s.cuts,
            final=original.stamp(payload(s,p,{})),down=int(p.down))


def integrity(net,pair,atlas,face,plan):
    cfg,msg=page(atlas,face,plan,0)
    p=world.Desk(atlas,cfg,msg)
    start=circuit.initial(net,pair)
    cold=p.frame().copy()
    assert circuit.marker(cold)
    # No new motion or speech from a stale or unmarked request.
    neutral=cold.copy()
    neutral[90:94,60:710]=255
    for view,age in ((cold,1),(neutral,0)):
        command,s,heard=circuit.tick(net,view,start,age)
        assert not command.any()and heard is None and s.working.speech is None
    a,first,t=circuit.tick(net,cold,start)
    assert t is not None and first.arrivals==1
    p.wish="distractor"
    p.message="unrelated"
    p.mapping=p.mapping[::-1]
    p.submit=33
    b,second,u=circuit.tick(net,cold.copy(),start)
    assert np.array_equal(a,b)and actor.equal(t,u)
    assert checksum(first.working,p)==checksum(second.working,p)
    p.active=False
    p.changed=True
    before=r.fingerprint(first.working.speech)
    for _ in range(256):
        act,first,x=circuit.tick(net,p.frame(),first)
        assert not act.any()and x is None
    assert r.fingerprint(first.working.speech)==before and first.arrivals==1
    return w.stamp([a.tolist(),before,first.elapsed])


@torch.inference_mode()
def run_panel(h,i,a,phase,group):
    assert group in trials.SERIES and phase in ("probe","exam","replay")
    base.room(h)
    start=monotonic()
    source=place(h,i,a)
    root=source/group
    net,pair,record=retrieve(h,i,a)
    exam=trials.panels(group)
    assert len(exam)==20 and all(z["task"]=="contact" for z in exam[12:])
    face=record["face"]
    atlas,finger=surface.atlas(h)
    check=integrity(net,pair,atlas,face,exam[0])
    ignore=sensor_test(net,pair,exam)
    info=dict(seed=i,arm=a,panel=group,face=face,policy=record["policy"],origin=w.digest(source/"port.json"),
       atlas=finger,desk=w.stamp(exam),files=scripts(),invariant=check,unaided=ignore,
       cap=world.LIMIT,quiet=world.GAP,idle=world.IDLE,records={})
    if phase=="probe":
        # Small deterministic restart and paired contact in the simulator.
        for idx in (12,16):
            item=visit(net,atlas,pair,face,exam[idx],None,False)
            assert visit(net,atlas,pair,face,exam[idx],None,True)==item
            print("probe",a,i,group,idx,item["elapsed"],item["held"],item["accepted"],flush=True)
        return
    if phase=="exam":root.mkdir(exist_ok=True)
    rev=phase=="replay"
    elapsed={}
    n=0
    for j in (reversed(range(12,20))if rev else range(12,20)):
        base.room(h)
        t=monotonic()
        label="case%02d"%j
        f=root/(label+".npz")
        out=visit(net,atlas,pair,face,exam[j],f,rev)
        item=dict(record=out,seal=w.digest(f),case=j)
        info["records"][label]=r.keep(root/(label+".json"),item,rev)
        elapsed[label]=monotonic()-t
        n+=out["elapsed"]
        print(a,i,group,phase,j,n,round(monotonic()-start,2),flush=True)
    if rev:assert w.read(root/"exam.json")["proof"]==info
    p=root/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==info
    else:w.write(p,dict(proof=info,seconds=monotonic()-start,cost=elapsed,ticks=n))


def main(h,i,a,phase,panel):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and not sys.flags.optimize and sys.flags.isolated
    assert i in range(1,4) and a=="live"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if phase=="assemble":assemble(h,i,a)
    else:run_panel(h,i,a,phase,panel)


if __name__=="__main__":main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
