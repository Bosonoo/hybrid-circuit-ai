"""ADJOIN. Swap frozen readers only between independent trials, then save one complete conversation."""
from contextlib import contextmanager
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placecard_run as parent
import adjoin_fit as training
from placecard_run import (prior,identity,grouped,observe,decode)
from adjoin_fit import (data,old,torch,setup,pin,read,save,sha,folder,guard,cases,fingerprint)
from adjoin_cases import ARMS,SOURCES,HEADS,CHECK

TEST=tuple(range(48))
PHASES=("check","exam","repeat")
ORIGINAL=tuple(a+"_original"for a in SOURCES)


def name(d,a,k,phase):
    assert a in ARMS and k in TEST and phase in (*PHASES,"snapshot","control")
    p=d/(f"{phase}_{a}_{k}."+("pt"if phase in ("snapshot","control")else "json"))
    assert p.resolve()==p
    return p


@contextmanager
def apply(actor,node,head):
    old_head=actor.author.command
    assert not head.training and not any(p.requires_grad for p in head.parameters())
    try:
        with parent.install(actor,node):
            actor.author.command=head
            yield
    finally:
        actor.author.command=old_head


def controls(h,i,stage):
    assert stage in ("exam","repeat")
    d=old.folder(h,i)
    meta=read(d/"ready.json")["config"]
    ref=parent.ancestors(h,i)
    assert meta["parent"]==pin(ref)and meta["seed"]==i and meta["script"]==sha(Path(parent.__file__))
    def get(s,n):
        raw=parent.checked(d,meta,ref,s,n,"exam")
        if stage=="repeat":assert raw["proof"]==parent.checked(d,meta,ref,s,n,stage)["proof"]
        return raw["proof"]
    return meta,{s:{k:get(s,k)for k in CHECK}for s in SOURCES}


def code():
    return dict(run=sha(Path(__file__)),fit=pin(training.code()),prior=sha(Path(parent.__file__)))


def assemble(h,i):
    actor,nodes,cfg=data.prepare(h,i)
    heads={}
    previous,refs=controls(h,i,"exam")
    assert pin(previous["origin"])==cfg["record"]
    branches={}
    models={}
    for b in HEADS:
        heads[b],receipt=training.load(h,i,b,cfg)
        branches[b]=dict(command=fingerprint(heads[b].state_dict()),proof=pin(receipt))
    for a in ARMS:
        s,b=a.split("_")
        with apply(actor,nodes[s],heads[b]):
            key=identity(actor)
        models[a]=key
        if b=="original":
            assert previous["models"][s]["actor"]==key
            assert previous["models"][s]["weight"]==cfg["readers"][s]["net"]
    assert len(set(models.values()))==len(ARMS)and identity(actor)==cfg["actor"]
    return actor,nodes,heads,dict(seed=i,origin=cfg,readers=branches,models=models,
               source=pin(previous),refs=pin(refs),code=grouped(code)),refs


def visit(d,actor,a,k,scene,previous,control):
    history,checks,signals=[],[],[]
    state=None
    visits=[]
    hook=actor.author.net.threader.register_forward_hook(observe(visits))
    try:
        for j,(role,text) in enumerate(scene["turns"]):
            if j+1==len(scene["turns"]):
                assert role=="place" and state is not None
                stamp,restored=prior.old.restore(name(d,a,k,"control"if control else "snapshot"),state,previous)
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


def worlds(i,k,phase):
    if phase=="check":
        assert k in CHECK
        return cases.previous.deck(i)[k]
    return cases.deck()[k]


def checked(d,cfg,refs,a,k,phase):
    result=prior.old.sealed(name(d,a,k,phase))
    rec=result["proof"]
    scene=worlds(cfg["seed"],k,phase)
    assert (rec["cfg"],rec["arm"],rec["n"],rec["study"])==(pin(cfg),a,k,pin(scene))
    assert rec["snapshot"]==sha(name(d,a,k,"control"if phase=="check"else "snapshot"))
    assert len(rec["history"])==len(rec["signals"])==len(scene["turns"])
    assert all(z["query"]==pin(line)for (_,line),z in zip(scene["turns"],rec["history"],strict=True))
    assert all(p["reply"]["state"]==q["before"]for p,q in zip(rec["history"],rec["history"][1:]))
    if phase=="check":
        assert a in ORIGINAL
        reference=refs[a.split("_")[0]][k]
        for key in ("history","checks","signals"):assert rec[key]==reference[key]
    return result


def ready(d,cfg,refs):
    proofs=[checked(d,cfg,refs,a,k,"check")["digest"]for a in ORIGINAL for k in CHECK]
    return dict(config=cfg,controls=proofs)


@torch.no_grad()
def run(h,i,phase):
    assert phase in PHASES
    d=folder(h,i)
    t=time.monotonic()
    guard(d,t)
    actor,nodes,heads,cfg,refs=assemble(h,i)
    latch=d/"ready.json"
    test=phase=="check"
    rev=phase=="repeat"
    if not test:assert read(latch)==ready(d,cfg,refs)
    direction=-1 if rev else 1
    for a in (ORIGINAL if test else ARMS[::direction]):
        s,b=a.split("_")
        with apply(actor,nodes[s],heads[b]),prior.old.sim.model.routed(actor.author.net,"slow"):
            assert identity(actor)==cfg["models"][a]
            ids=CHECK if test else TEST[::direction]
            for offset in range(0,len(ids),12):
                begin,spent=time.monotonic(),0.
                for n in ids[offset:offset+12]:
                    path=name(d,a,n,phase)
                    previous=checked(d,cfg,refs,a,n,"exam")["proof"]if rev else None
                    if not path.is_file():
                        start=time.monotonic()
                        x=worlds(i,n,phase)
                        result=visit(d,actor,a,n,x,previous["snapshot"]if rev else None,test)
                        proof=dict(cfg=pin(cfg),arm=a,n=n,study=pin(x),**result)
                        if rev:assert previous==proof
                        save(path,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-start))
                    row=checked(d,cfg,refs,a,n,phase)
                    if rev:assert row["proof"]==previous
                    spent+=row["seconds"]
                    guard(d,begin)
                    assert spent<=3600
                assert identity(actor)==cfg["models"][a]
                print("ADJOIN",i,phase,a,offset,round(spent,1),flush=True)
        assert identity(actor)==cfg["origin"]["actor"]
    if test:
        if not latch.is_file():save(latch,ready(d,cfg,refs))
        assert read(latch)==ready(d,cfg,refs)
    assert cfg["code"]==grouped(code)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
