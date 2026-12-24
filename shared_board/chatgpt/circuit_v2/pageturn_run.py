"""PAGETURN. No live desktop. Package, restore or score synthetic visits."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import os
import struct
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageturn_cell as policy
import pagekeep_run as old
import sourceviewr_run as history
import sourceview_run as compare
from sourceview_fit import ref
from foldoutr_cell import observe
import pagewire_run as prior
import keybrake_run as joint
import secondpost_fit as fitting
from bookroom_run import w,room,desk,keep,trials
from broadsheet_run import world,page,snapshot,gap,original,payload,fresh,actor,checksum,r

ARMS=policy.ARMS
circuit=policy



def scripts():
    return {**history.files(),**{k:w.digest(Path(__file__).with_name(k+".py"))
                     for k in ("pageturn_cell","pageturn_run")}}


def place(h,i,a=None):
    p=h/f"v2pageturn{i}"
    return p if a is None else p/a


def assemble(h,i,a):
    assert a=="scan"
    root=place(h,i)
    room(h)
    live,pair,record=old.retrieve(h,i,"keep")
    earlier=live.readout
    kit,desc=history.load(h,i)
    layer=policy.Return(i,earlier.letters,a)
    state=layer.state_dict()
    after={k:v for k,v in state.items() if k not in earlier.state_dict()}
    assert set(after)=={"selector."+k for k in kit["bounded"].state_dict()}|{"position."+k for k in kit["inspect"].state_dict()}
    layer.load_state_dict({**after,**earlier.state_dict()},strict=True)
    layer.position.load_state_dict(kit["inspect"].state_dict(),strict=True)
    layer.selector.load_state_dict(kit["bounded"].state_dict(),strict=True)
    assert desc["columns"]==ref.r.freeze(live.clock.net.interaction.cols)
    live.readout=layer.requires_grad_(False).eval()
    alphabet=(h/"v2books/edition1/alphabet.json").read_bytes()
    assert w.digest(h/"v2books/edition1/alphabet.json")==w.ALPHABET
    arrays=policy.encode(live,pair,alphabet,i)
    numbers=policy.describe(live,pair)
    assert all(numbers[k]==v for k,v in record["numbers"].items())
    assert numbers["selector"]==15580 and numbers["position"]==5632
    origin=old.place(h,i)
    with np.load(origin/"bundle.npz",allow_pickle=False)as z:
        assert all(np.array_equal(z[k],arrays[k])for k in z.files)
    root.mkdir(exist_ok=True)
    path=root/"bundle.npz"
    pending=root/"bundle_pending.npz"
    room(h)
    if not path.exists():
        with pending.open("xb")as f:np.savez(f,**arrays)
        assert not path.exists()
        pending.rename(path)
    signs=policy.b.signatures(arrays)
    with np.load(path,allow_pickle=False)as z:assert signs==policy.b.signatures(dict(z))
    receipt=dict(seed=i,default=a,previous=record["policy"],earlier=w.digest(origin/"port.json"),
                face=record["face"],files=scripts(),training=desc,policy=policy.b.sha(path),
                numbers=numbers,bytes=path.stat().st_size,data=w.stamp(signs))
    keep(root/"port.json",receipt)
    print("port",a,i,numbers["writer"],numbers["added_state"],receipt["data"],flush=True)

def retrieve(h,i,a):
    root=place(h,i)
    rec=w.read(root/"port.json")
    assert rec["seed"]==i and rec["default"]=="scan" and scripts()==rec["files"]
    file=root/"bundle.npz"
    try:policy.load(file,"0"*64,a)
    except ValueError as e:assert str(e)=="wrong bundle"
    else:raise AssertionError("unverified archive")
    net,pair,seed,arm=policy.load(file,rec["policy"],a)
    assert (seed,arm)==(i,a)and policy.describe(net,pair)==rec["numbers"]
    return net,pair,rec




def panel(atlas,p):
    # Constant second window for the entire turn. Transcribed by the
    # same visual front end. No pointer or verdict from the simulator.
    return world.Desk(atlas,p.case,p.leaf).render()


def post(p,atlas,cfg,text):
    # One real, most recent submission. No relevance filter. If no
    # answer was submitted the preceding document is still visible.
    page=p.send[:policy.lens.VIEW]if p.submit else p.leaf
    p.post(atlas,cfg,text)
    p.leaf=page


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
    # Reproduce frozen source decisions and numerical spelling on three
    # artificial screens. Alter the visible sheet, not any hidden label.
    cfg,msg=page(atlas,face,plan,3)
    p=world.Desk(atlas,cfg,msg)
    s=circuit.initial(net,pair)
    kit=dict(bounded=net.readout.selector,inspect=net.readout.position)
    prior=[]
    for text in ("Mila the sailor came home.","Haru the porter lost the map.",""):
        p.leaf=text
        view=panel(atlas,p)
        item=circuit.receive(net,p.frame(),pair,False)
        assert item is not None
        speech=policy.begin(net,None,item)
        obs=policy.collect(net,view,pair,speech,item)
        route=int(obs.detected[0,policy.ORIGINAL+3])
        read=route==2 and net.readout.mode=="scan"
        focus=compare.visual(net,kit,pair,atlas,cfg,text)[0]if read else None
        ref=speech.detected.clone()
        if route!=1:ref[:,0]=0
        s0=speech._replace(detected=ref)
        tape=[]
        for k in range(12):
            raw,_,active=net.readout.currents(s0.output,s0.detected,s0.evidence,s0.onset,s0.pending)
            before=policy.lens.spelling(focus,k,raw)
            z,_,act=net.readout.currents(obs.output,obs.detected,obs.evidence,obs.onset,obs.pending)
            assert torch.equal(before,z)
            nxt=z.masked_fill(~net.mask,-torch.inf).argmax(1)
            tape.append(int(nxt))
            focus=policy.lens.confirmed(focus,k,nxt[0])
            obs=actor.advance(net.clock,net.readout,obs,nxt,act)
            s0=actor.advance(net.clock,net.readout,s0,nxt,active)
            assert torch.equal(obs.author,s0.author)
            if int(nxt)==3:break
        prior.append(tape)
    return w.stamp(prior)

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
    evidence=(pref[policy.ORIGINAL:].tolist()if used else [-1]*len(policy.LABELS))
    record["vision"]=dict(zip(policy.LABELS,evidence,strict=True))
    record["page"]=w.stamp(p.leaf)
    record["chars"]=len(p.leaf)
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
