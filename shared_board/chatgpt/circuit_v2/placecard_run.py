"""PLACECARD. A free conversation with a single author. Inspect only after its actions."""
from pathlib import Path
from contextlib import contextmanager
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placecard_fit as training
import midship_run as prior
from placecard_fit import (setup,sha,save,read,fingerprint,identity,folder,guard,pin,
                           ARMS,torch,cases,grouped)
from loom_counts import rows

CHECK=(2,18,36,39,40)
PHASES=("check","exam","repeat")


def name(d,a,k,phase):
    assert k in cases.ALL and a in ARMS and phase in (*PHASES,"snapshot")
    p=d/(f"state_{a}_{k}.pt" if phase=="snapshot" else f"{phase}_{a}_{k}.json")
    assert p.resolve()==p
    return p


def ancestors(h,i):
    refs=[r for r in rows("records","midship") if r["seed"]==i and r["arm"]=="joint"]
    assert [r["n"]for r in refs]==list(cases.OLD)
    d=prior.folder(h,i)
    stamps={}
    for n,r in enumerate(refs):
        a,b=[prior.old.sealed(prior.name(d,"joint",n,p))for p in ("exam","repeat")]
        assert a["proof"]==b["proof"] and a["digest"]==r["digest"]
        x=a["proof"]
        assert x["task"]==pin(cases.deck(i)[n]) and x["snapshot"]==sha(prior.name(d,"joint",n,"state"))
        stamps[n]=pin((x["history"],x["checks"]))
    return stamps


@contextmanager
def install(actor,new):
    bank=actor.author.net
    old=bank.threader
    assert old.vote.arm==new.vote.arm=="guide" and not old.flat and not new.flat
    assert not new.training and not any(q.requires_grad for q in new.parameters())
    try:
        bank["threader"]=new
        yield
    finally:
        bank["threader"]=old


def assemble(h,i):
    actor,info=training.origin(h,i)
    initial=actor.author.net.threader.state_dict()
    nets={}
    specs={}
    practice=None
    for a in ARMS:
        node,note=training.trained(h,i,a,info,initial)
        nets[a]=node
        with install(actor,node):
            stamp=identity(actor)
        if note is not None:
            if practice is None:practice=note["cfg"]["practice"]
            assert practice==note["cfg"]["practice"]
        specs[a]=dict(actor=stamp,weight=fingerprint(node.state_dict()),fit=pin(note))
    assert identity(actor)==info["actor"]==specs["joint"]["actor"]
    assert len(set(x["actor"]for x in specs.values()))==len(ARMS)
    ref=ancestors(h,i)
    cfg=dict(seed=i,script=sha(Path(__file__)),models=specs,origin=info,parent=pin(ref))
    return actor,nets,cfg,ref


def observe(history):
    def record(_,args,out):
        u,v=out
        assert len(u)==len(v)==1 and u.size(1)==5
        history.append((u[0].clone(),v[0].clone()))
    return record


def decode(history):
    assert history and all(torch.equal(x,history[0][0])and torch.equal(y,history[0][1])for x,y in history)
    u,v=history[0]
    assert all(y.isfinite().all()for y in (u,v))
    gap=lambda z:round(1.e6*float(z.topk(2).values.diff().abs().item()))
    return dict(calls=len(history),vote=int(u.argmax()),focus=int(v.argmax()),gap=gap(u),
                distance=gap(v),signals=fingerprint(history[0]))


def visit(d,actor,a,k,scene,previous):
    history,checks,signals=[],[],[]
    state=None
    visits=[]
    hook=actor.author.net.threader.register_forward_hook(observe(visits))
    try:
        for j,(role,text) in enumerate(scene["turns"]):
            if j+1==len(scene["turns"]):
                assert role=="place" and state is not None
                stamp,restored=prior.old.restore(name(d,a,k,"snapshot"),state,previous)
                if previous is not None:state=restored
            visits.clear()
            out,state,scores=prior.old.earlier.runline(actor.author,text,state)
            signals.append(decode(visits))
            history.append(out)
            if role=="route":checks.append(prior.old.earlier.examiner(actor.author,scores,scene["endpoint"]))
    finally:
        hook.remove()
    assert len(checks)==int(bool(scene["key"]))
    assert history[0]["before"] is None and all(x["reply"]["state"]==y["before"]for x,y in zip(history,history[1:]))
    return dict(history=history,checks=checks,signals=signals,snapshot=stamp)


def checked(d,cfg,ref,a,k,phase):
    data=prior.old.sealed(name(d,a,k,phase))
    rec=data["proof"]
    scene=cases.deck(cfg["seed"])[k]
    assert (rec["cfg"],rec["arm"],rec["n"],rec["study"])==(pin(cfg),a,k,pin(scene))
    assert rec["snapshot"]==sha(name(d,a,k,"snapshot"))
    assert len(rec["history"])==len(rec["signals"])==len(scene["turns"])
    assert all(y["query"]==pin(line) for (_,line),y in zip(scene["turns"],rec["history"],strict=True))
    if a=="joint" and k in cases.OLD:assert pin((rec["history"],rec["checks"]))==ref[k]
    return data


def before(d,cfg,ref):
    return dict(config=cfg,receipts=[checked(d,cfg,ref,"joint",n,"check")["digest"]for n in CHECK])


@torch.no_grad()
def run(h,i,phase):
    assert phase in PHASES
    t=time.monotonic()
    d=folder(h,i)
    guard(d,t)
    actor,nets,cfg,ref=assemble(h,i)
    latch=d/"ready.json"
    if phase!="check":assert read(latch)==before(d,cfg,ref)
    rev=phase=="repeat"
    direction=-1 if rev else 1
    for a in (("joint",) if phase=="check" else ARMS[::direction]):
        with install(actor,nets[a]),prior.old.sim.model.routed(actor.author.net,"slow"):
            assert identity(actor)==cfg["models"][a]["actor"]
            visits=CHECK if phase=="check"else cases.ALL[::direction]
            for offset in range(0,len(visits),12):
                begin,spent=time.monotonic(),0.
                for n in visits[offset:offset+12]:
                    guard(d,begin,spent)
                    path=name(d,a,n,phase)
                    previous=checked(d,cfg,ref,a,n,"exam")["proof"]if rev else None
                    if not path.exists():
                        start=time.monotonic()
                        x=cases.deck(i)[n]
                        result=visit(d,actor,a,n,x,previous["snapshot"]if rev else None)
                        proof=dict(cfg=pin(cfg),arm=a,n=n,study=pin(x),**result)
                        if rev:assert proof==previous
                        save(path,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-start))
                    doc=checked(d,cfg,ref,a,n,phase)
                    if rev:assert previous==doc["proof"]
                    if phase!="check" and a=="joint" and n in CHECK:
                        assert checked(d,cfg,ref,a,n,"check")["proof"]==doc["proof"]
                    spent+=doc["seconds"]
                    guard(d,begin,spent)
                print("PLACECARD",i,phase,a,offset,round(spent,1),flush=True)
            assert identity(actor)==cfg["models"][a]["actor"]
        assert identity(actor)==cfg["origin"]["actor"]
    if phase=="check":
        if not latch.exists():save(latch,before(d,cfg,ref))
        assert read(latch)==before(d,cfg,ref)
    assert cfg["origin"]["scripts"]==grouped(training.code) and cfg["script"]==sha(Path(__file__))


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
