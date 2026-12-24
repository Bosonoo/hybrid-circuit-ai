"""PAGETURNR. Same single policy bundle. Additional mutable electrical trace."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageturnr_cell as policy
import pageturn_run as base
from pageturn_run import (np,torch,struct,sha256,os,monotonic,w,desk,world,page,actor,snapshot,
        original,payload,gap,post,room,fresh,checksum,r,panel,fitting,keep,trials)
ARMS=policy.ARMS
circuit=policy


def scripts():
    return {**base.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))
             for k in ("pageturnr_cell","pageturnr_run")}}


def place(h,i,a=None):
    p=h/f"v2pageturnr{i}"/"ready"
    return p if a is None else p/a


def assemble(h,i,a):
    assert a=="seal"
    room(h)
    orig=base.place(h,i)
    prev=w.read(orig/"port.json")
    assert prev["files"]==base.scripts()
    live,pair,j,_=policy.load(orig/"bundle.npz",prev["policy"],a)
    numbers=policy.describe(live,pair)
    assert j==i and numbers["added_state"]==702
    assert all(numbers[k]==n for k,n in prev["numbers"].items()if k!="added_state")
    receipt=dict(seed=i,default=a,earlier=w.digest(orig/"port.json"),face=prev["face"],
                 policy=prev["policy"],files=scripts(),numbers=numbers)
    root=place(h,i)
    root.mkdir(parents=True,exist_ok=True)
    keep(root/"port.json",receipt)
    print("PAGETURNR",i,numbers["added_state"],prev["policy"],flush=True)


def retrieve(h,i,a):
    root=place(h,i)
    rec=w.read(root/"port.json")
    assert rec["seed"]==i and rec["default"]=="seal" and scripts()==rec["files"]
    orig=base.place(h,i)
    assert w.digest(orig/"port.json")==rec["earlier"] and w.read(orig/"port.json")["policy"]==rec["policy"]
    net,pair,seed,arm=policy.load(orig/"bundle.npz",rec["policy"],a)
    assert (seed,arm)==(i,a) and policy.describe(net,pair)==rec["numbers"]
    return net,pair,rec


def inspect(net,pair,atlas,face,plan):
    cfg,msg=page(atlas,face,plan,0)
    p=world.Desk(atlas,cfg,msg)
    p.leaf=""
    start=circuit.initial(net,pair)
    cold=p.frame().copy()
    side=panel(atlas,p)
    assert circuit.marker(cold)
    neutral=cold.copy()
    neutral[90:94,60:710]=255
    for view,age in ((cold,1),(neutral,0)):
        command,s,heard=circuit.tick(net,view,start,age,pane=side)
        assert not command.any()and heard is None and s.working.speech is None
    a,first,t=circuit.tick(net,cold,start,pane=side)
    assert t is not None and first.arrivals==1
    p.wish="distractor"
    p.message="unrelated"
    p.mapping=p.mapping[::-1]
    p.submit=33
    p.leaf="A different simulated page."
    b,second,u=circuit.tick(net,cold.copy(),start,pane=side.copy())
    assert np.array_equal(a,b)and actor.equal(t,u)
    assert checksum(first.working,p)==checksum(second.working,p)
    p.active=False
    p.changed=True
    before=r.fingerprint(first.working.speech)
    for _ in range(256):
        act,first,x=circuit.tick(net,p.frame(),first,pane=side)
        assert not act.any()and x is None
    assert r.fingerprint(first.working.speech)==before and first.arrivals==1
    return w.stamp([a.tolist(),before,first.elapsed])


def reference(net,pair,atlas,face,plan):
    # Every position in the 224-character field can reject a single
    # substitution. This makes no claim for compensating substitutions.
    c=policy
    full="".join(chr(32+j%95)for j in range(224))
    ref=c.trace(full)
    assert int(256*ref[-1])==224
    for j in range(len(full)):
        a,b=ord(full[j])-32,(ord(full[j])-31)%95
        d=ref.clone()
        d[j%c.WIDTH]+=2*(b-a)*(1 if (j//c.WIDTH)%2==0 else -1)/1024.
        assert float((d-ref).abs().max())>1e-6
        if j%16==0:assert torch.equal(d,c.trace(full[:j]+chr(b+32)+full[j+1:]))
    assert not torch.equal(ref,c.trace(full[:-1]))
    return w.stamp(ref.tolist())


def segment(net,s,p,request,atlas,split=False,notice=False):
    # All targets and checks below are post-action measurements. Only pixels
    # and the previous recurrent state are passed to the acting policy.
    pane=panel(atlas,p)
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
        a,s,item=circuit.tick(net,rgb,s,pane=pane)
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
                      spread=float(pref[3:].norm()),retained=fitting.index(pref[3:policy.ORIGINAL]))
    else:record.update(word=-1,peak=0.,gate=0.,write=0.,spread=0.,retained="")
    evidence=(pref[policy.ORIGINAL:policy.SPLIT].tolist()if used else [-1]*len(policy.LABELS))
    record["vision"]=dict(zip(policy.LABELS,evidence,strict=True))
    record["page"]=w.stamp(p.leaf)
    record["chars"]=len(p.leaf)
    if used:
        tail=pref[policy.SPLIT:]
        record["sketch"]=w.stamp(tail.tolist())
        if record["submitted"]:
            assert torch.equal(tail,policy.trace(record["sent"]))
    else:record["sketch"]=""
    return s,record


def visit(net,atlas,pair,face,task,file,reverse):
    active=task["task"]=="contact"
    p=world.Desk(atlas,*page(atlas,face,task,0))
    p.leaf=""
    s=circuit.initial(net,pair)
    log=[]
    s,v=segment(net,s,p,task["posts"][0][0],atlas,split=active)
    log.append(v)
    if not active:
        s=gap(net,s,p)
        post(p,atlas,*page(atlas,face,task,1))
        s,v=segment(net,s,p,task["posts"][1][0],atlas)
        log.append(v)
    s,p,log,receipt=snapshot(file,s,p,log,atlas,reverse)
    held=int(p.down)
    boundary=p.time
    if active:
        msg=task["posts"][1][0]
        if p.down:
            p.break_in(msg)
            s,v=segment(net,s,p,msg,atlas,notice=True)
        else:
            # No prior key. Still display the second owner request, and
            # retain the missing interruption as an explicit failure.
            s=gap(net,s,p)
            post(p,atlas,*page(atlas,face,task,1))
            s,v=segment(net,s,p,msg,atlas)
        log.append(v)
    for n in (2,3):
        if n==3:
            rest=None if file is None else file.with_suffix('.again.npz')
            s,p,log,latest=snapshot(rest,s,p,log,atlas,reverse)
        s=gap(net,s,p)
        post(p,atlas,*page(atlas,face,task,n))
        s,v=segment(net,s,p,task["posts"][n][0],atlas)
        log.append(v)
    s=gap(net,s,p)
    assert len(log)==4
    return dict(identity=w.stamp(task),through=log,snapshot=receipt,latest=latest,held=held,boundary=boundary,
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
    check=inspect(net,pair,atlas,face,exam[0])
    ignore=reference(net,pair,atlas,face,exam[0])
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
        item=dict(record=out,seal=w.digest(f),late=w.digest(f.with_suffix(".again.npz")),case=j)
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
