"""PAGEWIRE. One shared candidate checkpoint in a marked keyboard simulation."""
from pathlib import Path
from time import monotonic
import os
import sys
import gc
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagewire_cell as policy
import bookroom_run as parent
from bookroom_run import w,room,desk,keep,trials
from broadsheet_run import world,page,circuit,snapshot,gap,original,payload
import relaytime_fit as fit
import bridgework_cell as earlier
from bridgework_cases import previous

ARMS=policy.ARMS


def scripts():
    names=("pagewire_cell","pagewire_run","relaytime_fit","relaytime_cell","relaytime_cases")
    return {**parent.scripts(),**fit.prior.code(),
            **{k:w.digest(Path(__file__).with_name(k+".py"))for k in names}}


def place(h,i,a=None):
    p=h/f"v2pagewire{i}"
    return p if a is None else p/a


def prepare(h,i,a):
    prev=fit.prior.folder(h,"onceballadlarge",i)
    config=w.read(prev/"settings.json")
    mat=fit.folder(h,i)
    learned=w.read(mat/"settings.json")
    assert w.read(mat/"restore.json")["fit"]==w.digest(mat/"fit.json")
    assert learned["method"]=={k:w.digest(Path(__file__).with_name(k+".py"))for k in learned["method"]}
    assert config["method"]==fit.prior.code() and config["vocab"]==learned["vocab"]
    assert config["origin"]==learned["source"] and config["fixed"]==learned["bank"]
    sign=w.read(prev/"fit.json")
    assert sign["settings"]==w.digest(prev/"settings.json")
    assert w.read(prev/"replay.json")["exam"]==w.digest(prev/"exam.json")
    gate=sign["models"]["learned"]
    source=h/f"v2knotwork{i}"
    assert w.digest(source/"recent.json")==config["origin"]
    assert w.digest(source/"recent.npz")==w.read(source/"recent.json")["model"]
    assert w.digest(prev/"learned.npz")==gate["model"]
    _,words,pieces=previous.contacts(h,i)
    assert fit.c.signature(words)==learned["vocab"]
    branch=policy.Spelling(i,a,torch.from_numpy(pieces))
    fit.prior.prior.restore(source/"recent.npz",branch.net)
    fit.prior.prior.restore(prev/"learned.npz",branch.pref)
    assert fit.stamp(branch.net)==learned["bank"] and fit.stamp(branch.pref)==gate["numerical"]
    branch.stop.load_state_dict(fit.restore(mat)["timed"].state_dict(),strict=True)
    proof=dict(bridge=w.digest(prev/"replay.json"),reader=w.digest(source/"recent.json"),
               timeline=w.digest(mat/"restore.json"),relay=fit.stamp(branch.net),
               opening=fit.stamp(branch.pref),stop=fit.stamp(branch.stop),lexicon=learned["vocab"])
    return words,branch,proof


def assemble(h,i,a):
    assert a=="double"
    root=place(h,i)
    source=parent.place(h,i,"linked")
    room(h)
    live,pair,record=parent.retrieve(h,i,"linked")
    words,branch,desc=prepare(h,i,a)
    policy.attach(live,words,branch)
    alphabet=(h/"v2books/edition1/alphabet.json").read_bytes()
    assert w.digest(h/"v2books/edition1/alphabet.json")==w.ALPHABET
    arrays=policy.encode(live,pair,alphabet,i)
    numbers=policy.describe(live,pair)
    assert all(numbers[k]==v for k,v in record["numbers"].items())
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
    assert rec["seed"]==i and rec["default"]=="double" and scripts()==rec["files"]
    file=root/"bundle.npz"
    try:policy.load(file,"0"*64,a)
    except ValueError as e:assert str(e)=="wrong bundle"
    else:raise AssertionError("unverified archive")
    net,pair,seed,arm=policy.load(file,rec["policy"],a)
    assert (seed,arm)==(i,a)and policy.describe(net,pair)==rec["numbers"]
    return net,pair,rec


def sensor_test(net,pair,exam):
    # Post controls cannot select an ordinary reply. They retain their
    # original role during hardware contact. Hold the perceived words fixed.
    letters=policy.Letters(net.readout.letters)
    evidence=[]
    for scene in exam[:2]:
        t=net.sensor.encode(scene["posts"][0][0])
        assert t is not None
        x=desk.fresh(net,t)
        y=desk.fresh(net,t._replace(lag=np.concatenate((t.lag[:-3],np.roll(t.lag[-3:],1)))))
        assert x==y
        z=torch.from_numpy(t.contacts[None])
        r=torch.from_numpy(t.lag[None])
        layer=net.readout
        info,choice=layer.gather(z,r)
        state=layer.net.hear(z)
        d=int(info[0,1])
        if net.readout.arm!="timed":
            assert d==(1 if layer.arm=="single"else 2)
            reference=layer.net.select(state,r[:,:131],d==1)
        else:
            path,trace=policy.time.trajectory(layer.net,state,r[:,:131])
            assert d==int(policy.time.position(layer.stop(trace))[0])
            reference=path[:,d-1]
        torch.testing.assert_close(reference.softmax(1),choice)
        assert torch.equal(info[:,:1],layer.pref(torch.cat((state[:,0],r[:,:131]),1)))
        # Compare the packed continuation with the original causal spelling
        # on its own first answer and check that it expires after the stop.
        raw=torch.zeros(1,4096)
        first=torch.ones(1,dtype=torch.bool)
        pending=layer.initial(1)
        mass=choice*info[:,:1]
        for k in range(layer.width+1):
            voltage,_,active=layer.currents(raw,info,choice,first,pending)
            baseline=letters.add(raw,mass,k) if k<layer.width else raw
            torch.testing.assert_close(voltage,baseline)
            token=voltage.argmax(1)
            first=torch.zeros_like(first)
            pending=layer.commit(token,active)
            if k<layer.width:mass=mass*(letters.words[:,k]==token[0])[None]
        evidence.append(x)
    return w.stamp(evidence)


def segment(net,s,p,request,split=False,notice=False):
    # These values are read only after the entire segment finishes.
    s,v=desk.segment(net,s,p,request,split,notice)
    used=bool(v["accepted"] and not notice)
    features=s.working.speech.detected[0]if used else None
    v.update(thought=int(features[1])if used else 0,
             spelling=float(features[0])if used else 0.)
    assert 0<=v["spelling"]<=1 and 0<=v["thought"]<=8
    return s,v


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
    check=desk.integrity(net,pair,atlas,face,exam[0])
    ignore=sensor_test(net,pair,exam)
    info=dict(seed=i,arm=a,panel=group,face=face,policy=record["policy"],origin=w.digest(source/"port.json"),
       atlas=finger,desk=w.stamp(exam),files=scripts(),invariant=check,unaided=ignore,
       cap=desk.world.LIMIT,quiet=desk.world.GAP,idle=desk.world.IDLE,records={})
    if phase=="probe":
        # Small deterministic restart and paired contact in the simulator.
        for idx in (12,16):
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
