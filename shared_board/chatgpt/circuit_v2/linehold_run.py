"""LINEHOLD. Paired closed-loop recovery from the original KEYBRAKE boundary."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import os
import sys
import struct
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import linehold_cell as circuit
import keybrake_run as prior
from keybrake_run import cases,w,r,base,surface,world,desk
from outturn_run import original,checksum,actor,payload,recovered,fresh,gap,page

ARMS=("original","paired")


def files():
    return {**prior.files(),**{x:w.digest(Path(__file__).with_name(x+".py"))
                          for x in ("linehold_cell","linehold_run")}}


def folder(h,i,arm):
    assert i in (1,2,3)and arm in ARMS
    return h/f"v2linehold{arm}{i}"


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


def resume(net,atlas,face,task,file,previous):
    assert task["task"]=="contact"
    with np.load(file,allow_pickle=False)as handle:loaded=dict(handle)
    receipt=original.stamp(loaded)
    assert receipt==previous["snapshot"]
    s,p,log=recovered(loaded,atlas)
    assert len(log)==1 and w.stamp(log[0])==w.stamp(previous["through"][0])
    held=int(p.down)
    boundary=p.time
    assert held==previous["held"]and boundary==previous["boundary"]
    msg=task["posts"][1][0]
    if p.down:
        p.break_in(msg)
        s,v=segment(net,s,p,msg,notice=True)
    else:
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


@torch.inference_mode()
def run(h,i,a,panel,mode):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert mode in ("probe","exam","replay") and a in ARMS
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    base.room(h)
    plans=cases.plans(panel)
    source=prior.folder(h,i,a)
    root=source/panel
    ref=prior.paired.record(root)
    net,pair,port=prior.load(h,i,a)
    atlas,light=surface.atlas(h)
    assert prior.files()==ref["code"] and w.stamp(plans)==ref["plans"]
    assert ref["port"]==w.digest(source/"port.json")and w.read(source/"port.json")==port
    assert ref["atlas"]==light and (ref["seed"],ref["arm"],ref["panel"])==(i,a,panel)
    check=desk.integrity(net,pair,atlas,port["face"],plans[0])
    assert check==ref["integrity"]and desk.sensor_test(net,pair,plans)==ref["sensor"]
    proof=dict(seed=i,arm=a,panel=panel,code=files(),port=ref["port"],policy=port["policy"],
             cases=w.digest(root/"replay.json"),integrity=check,sensor=ref["sensor"],records={})
    out=folder(h,i,a)/panel
    rev=mode=="replay"
    if mode=="exam":out.mkdir(exist_ok=True,parents=True)
    ticks=0
    indices=[12,16]if mode=="probe" else list(range(12,20))
    if rev:indices.reverse()
    for j in indices:
        base.room(h)
        name="case%02d"%j
        trace=root/(name+".json")
        frame=root/(name+".npz")
        assert w.digest(trace)==ref["records"][name]
        prev=w.read(trace)
        assert prev["case"]==j and prev["seal"]==w.digest(frame)
        before=prev["record"]
        row=resume(net,atlas,port["face"],plans[j],frame,before)
        first,second=[q["through"][1]for q in (row,before)]
        for k in ("heard","visible","cut","accepted","votes","first","before","edge"):
            assert first[k]==second[k],(j,k)
        if not row["held"]or first["cut"]or not first["accepted"]:
            assert row==before
        if mode=="probe":
            assert resume(net,atlas,port["face"],plans[j],frame,before)==row
        else:
            item=dict(record=row,source=ref["records"][name],case=j)
            path=out/(name+".json")
            proof["records"][name]=r.keep(path,item,rev or path.exists())
        ticks+=row["elapsed"]-row["boundary"]
        print("verified",i,a,panel,mode,j,ticks,round(monotonic()-start,2),flush=True)
    if mode=="probe":return
    if rev:assert w.read(out/"exam.json")["proof"]==proof
    dst=out/(mode+".json")
    if dst.exists():assert w.read(dst)["proof"]==proof
    else:w.write(dst,dict(proof=proof,ticks=ticks,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
