"""PAGEKEEP. No live desktop. Package, restore or score synthetic visits."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import os
import struct
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagekeep_cell as policy
import pagewire_run as prior
import keybrake_run as joint
import secondpost_fit as fitting
from bookroom_run import w,room,desk,keep,trials
from broadsheet_run import world,page,snapshot,gap,original,payload,fresh,actor,checksum,r

ARMS=policy.ARMS
circuit=policy


def scripts():
    names=("pagekeep_cell","pagekeep_run","secondpost_cell","secondpost_run",
           "secondpost_fit","secondpost_cases","linehold_cell","interlude_cases")
    return {**prior.scripts(),**joint.files(),
            **{k:w.digest(Path(__file__).with_name(k+".py"))for k in names}}


def place(h,i,a=None):
    p=h/f"v2pagekeep{i}"
    return p if a is None else p/a


def prepare(h,i,a):
    words,relay,proof=prior.prepare(h,i,"double")
    path=fitting.place(h,i)
    fit=w.read(path/"delayed.json")
    config=w.read(path/"settings.json")
    for k,v in config["method"].items():assert w.digest(Path(__file__).with_name(k+".py"))==v
    assert config["data"]==fitting.SEAL and config["seed"]==i
    assert config["lex"]==proof["lexicon"]and config["bank"]==proof["relay"]
    assert w.digest(path/"settings.json")==fit["settings"]
    assert w.digest(path/"delayed.npz")==fit["weights"] and fit["bank"]==config["bank"]
    held=w.read(path/"delayed_exam.json")
    check=w.read(path/"delayed_replay.json")
    assert check["exam"]==w.digest(path/"delayed_exam.json")
    assert check["signature"]==fitting.c.SIGN(held["proof"])
    assert held["proof"]["model"]==w.digest(path/"delayed.json")
    layer=policy.Spelling(i,a,relay.letters)
    fitting.word.restore(path/"delayed.npz",layer.permission)
    assert fitting.stamp(layer.permission)==fit["final"]
    learned=layer.state_dict()
    assert set(learned)-set(relay.state_dict())=={"permission."+k for k in layer.permission.state_dict()}
    layer.load_state_dict({**learned,**relay.state_dict()},strict=True)
    proof.update(switched=w.digest(path/"delayed.json"),recovered=w.digest(path/"delayed_replay.json"),
                 switch_fit=fit["final"],switch_config=fit["settings"])
    return words,layer,proof


def assemble(h,i,a):
    assert a=="keep"
    root=place(h,i)
    source=prior.parent.place(h,i,"linked")
    room(h)
    live,pair,hand=joint.load(h,i,"paired")
    record=w.read(source/"port.json")
    words,branch,desc=prepare(h,i,a)
    desc.update(hand=w.stamp(hand),**{("device_"+k):v for k,v in hand["inputs"].items()})
    policy.attach(live,words,branch)
    alphabet=(h/"v2books/edition1/alphabet.json").read_bytes()
    assert w.digest(h/"v2books/edition1/alphabet.json")==w.ALPHABET
    arrays=policy.encode(live,pair,alphabet,i)
    numbers=policy.describe(live,pair)
    assert all(numbers[k]==v for k,v in hand["numbers"].items())
    assert hand["face"]==record["face"]
    root.mkdir(exist_ok=True)
    path=root/"bundle.npz"
    partial=root/"bundle_pending.npz"
    room(h)
    if not path.exists():
        with partial.open("xb")as test:np.savez(test,**arrays)
        assert not path.exists()
        partial.rename(path)
    signatures=policy.b.signatures(arrays)
    with np.load(path,allow_pickle=False)as data:
        assert signatures==policy.b.signatures(dict(data))
    info=dict(seed=i,default=a,previous=record["policy"],earlier=w.digest(source/"port.json"),
                face=record["face"],files=scripts(),training=desc,policy=policy.b.sha(path),
                numbers=numbers,bytes=path.stat().st_size,data=w.stamp(signatures))
    keep(root/"port.json",info)
    print("port",a,i,numbers["writer"],numbers["links"],numbers["retained"],info["data"],flush=True)


def retrieve(h,i,a):
    root=place(h,i)
    rec=w.read(root/"port.json")
    assert rec["seed"]==i and rec["default"]=="keep" and scripts()==rec["files"]
    file=root/"bundle.npz"
    try:policy.load(file,"0"*64,a)
    except ValueError as e:assert str(e)=="wrong bundle"
    else:raise AssertionError("unverified archive")
    net,pair,seed,arm=policy.load(file,rec["policy"],a)
    assert (seed,arm)==(i,a)and policy.describe(net,pair)==rec["numbers"]
    return net,pair,rec



def sensor_test(net,pair,exam):
    # Every initial step must have the old spelling and cannot see the
    # contact interpretation. A later step must implement its declared field.
    items=[]
    read=net.readout
    for j in (0,4):
        before=None
        for q,(msg,_) in enumerate(exam[j]["posts"]):
            v=net.sensor.encode(msg)
            assert v is not None
            alt=v._replace(lag=np.concatenate((v.lag[:-3],np.roll(v.lag[-3:],1))))
            t=torch.from_numpy(v.contacts[None])
            rr=torch.from_numpy(v.lag[None])
            pref,mass=read.gather(t,rr,before)
            changed=read.gather(t,torch.from_numpy(alt.lag[None]),before)
            assert torch.equal(pref,changed[0])and torch.equal(mass,changed[1])
            if q==0:
                x,y=policy.wire.Spelling.gather(read,t,torch.cat((rr[:,:131],rr[:,-3:]),1))
                assert torch.equal(x,pref[:,:2])
                torch.testing.assert_close(y,mass,rtol=2e-5,atol=1e-6)
            past=read.net.initial(1)
            if before is not None and read.condition=="keep":past=before[:,3:].reshape_as(past)
            (update,_),vote,gate=policy.valve.touch(read.net,read.permission,
                                     (past,None),(t,rr[:,:131],rr[:,131:-3]))
            assert torch.equal(update.flatten(1),pref[:,3:])
            assert torch.equal(vote.softmax(1),mass)and torch.equal(gate,pref[:,2])
            items.append((r.fingerprint((pref,mass)),q))
            before=pref
    return w.stamp(items)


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
    used=bool(record["accepted"]and not notice)
    state=s.working.speech
    if used:
        mass=state.evidence[0]
        pref=state.detected[0]
        record.update(word=int(mass.argmax()),peak=float(mass.max()),gate=float(pref[0]),write=float(pref[2]),
                      spread=float(pref[3:].norm()),retained=fitting.index(pref[3:]))
    else:record.update(word=-1,peak=0.,gate=0.,write=0.,spread=0.,retained="")
    return s,record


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


def run_panel(h,i,a,phase,group):
    assert group in trials.SERIES and phase in ("probe","exam","replay")
    room(h)
    start=monotonic()
    source=place(h,i)
    root=source/a/group
    net,pair,record=retrieve(h,i,a)
    exam=trials.panels(group)
    face=record["face"]
    atlas,finger=desk.surface.atlas(h)
    check=integrity(net,pair,atlas,face,exam[0])
    ignore=sensor_test(net,pair,exam)
    info=dict(seed=i,arm=a,panel=group,face=face,policy=record["policy"],origin=w.digest(source/"port.json"),
       atlas=finger,desk=w.stamp(exam),files=scripts(),invariant=check,unaided=ignore,
       cap=desk.world.LIMIT,quiet=desk.world.GAP,idle=desk.world.IDLE,records={})
    if phase=="probe":
        # Small deterministic restart and paired contact in the simulator.
        for idx in (4,12,16):
            item=visit(net,atlas,pair,face,exam[idx],None,False)
            assert visit(net,atlas,pair,face,exam[idx],None,True)==item
            print("probe",a,i,group,idx,item["elapsed"],item["held"],item["accepted"],flush=True)
        return
    if phase=="exam":root.mkdir(parents=True,exist_ok=True)
    rev=phase=="replay"
    elapsed={}
    n=0
    for j in (reversed(range(len(exam)))if rev else range(len(exam))):
        room(h)
        t=monotonic()
        label="case%02d"%j
        f=root/(label+".npz")
        out=visit(net,atlas,pair,face,exam[j],f,rev)
        item=dict(record=out,seal=w.digest(f),case=j)
        info["records"][label]=desk.r.keep(root/(label+".json"),item,rev)
        elapsed[label]=monotonic()-t
        n+=out["elapsed"]
        print(a,i,group,phase,j,n,round(monotonic()-start,2),flush=True)
    if rev:assert w.read(root/"exam.json")["proof"]==info
    p=root/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==info
    else:w.write(p,dict(proof=info,seconds=monotonic()-start,cost=elapsed,ticks=n))


@torch.no_grad()
def main(h,i,a,phase,panel):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and not sys.flags.optimize and sys.flags.isolated
    assert i in range(1,4) and a in ARMS
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if phase=="assemble":assemble(h,i,a)
    else:run_panel(h,i,a,phase,panel)


if __name__=="__main__":main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
