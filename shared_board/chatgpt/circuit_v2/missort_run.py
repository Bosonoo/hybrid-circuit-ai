"""MISSORT. Branch the free writer only where its own command carries a nonzero change."""
from pathlib import Path
import sys, time, shutil
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intermission_run as before
import missort_cell as cell
from missort_cell import torch,ARMS
from intermission_run import (lab,earlier,identity,sim,sha,setup,pin,read,save,deck,grouped)
from pilothouse_run import fingerprint

ROOT="v2missort29"
TEST=(18,66)
PHASES=("check","exam","repeat")


def folders(h,i):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and all(not (q/".git").exists() for q in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,start,spent=0):
    assert shutil.disk_usage(d).free>17*2**30 and max(spent,time.monotonic()-start)<3600
    assert sum(q.stat().st_size for q in d.iterdir() if q.is_file())<384*2**20


def source():
    return dict(main=sha(Path(__file__)),cell=sha(Path(cell.__file__)),parent=pin(before.code()))


def config(h,i):
    cfg=before.config(h,i,before.reference(h,i))
    home=before.folder(h,i)
    assert read(home/"ready.json")["cfg"]==cfg
    return dict(seed=i,reference=cfg,source=grouped(source))


def step(author,unit,line,state,arm):
    selector=cell.Return(arm)
    raw=[]
    hook=cell.observe(raw,author,selector)
    start=unit.steps
    unit.samples=[]
    try:
        with patch.object(cell.parent,"offer",selector):
            reply,nxt,scores=earlier.runline(author,line,state)
        assert unit.steps==start+1 and unit.offer.item()==reply["route"]
        assert selector.called and len(raw)==1 and len(unit.samples)==len(reply["ids"])
        assert unit.samples[0][0]==0
        z=raw[0]+selector.pulse
        assert z.argmax(1).item()==reply["routes"][0]
        # Only a post-hoc comparison. No modification of the vocabulary or the actions.
        d=z[0].clone()
        d[7]=-torch.inf
        margin=z[0,7]-d.max()
        stats=dict(neutral=int(selector.neutral),entered=int(selector.entered),
                   value=round(selector.shift[0]*1.e6),opening=round(selector.shift[1]*1.e6),
                   pressure=round(margin.item()*1.e6),baseline=fingerprint(raw[0]),
                   excitation=fingerprint(selector.pulse),competition=fingerprint(z),
                   trace=pin(unit.samples))
        return reply,nxt,scores,stats
    finally:
        hook.remove()
        unit.offer=unit.samples=None


def same(x,y):
    if x is None or y is None:
        assert x is y
    else:
        assert len(x)==len(y) and all(torch.equal(a,b)for a,b in zip(x,y,strict=True))


def fork(actor,unit,d,i,n,previous):
    scene=deck(i)[n]
    reverse=previous is not None
    arms=ARMS[::-1] if reverse else ARMS
    state=dict.fromkeys(arms)
    groups={a:dict(history=[],checks=[],reads=[]) for a in arms}
    run=shared=0
    for k,(role,text)in enumerate(scene["turns"]):
        memory={}
        for a in arms:
            u=groups[a]
            prior=state[a]
            if k+1==len(scene["turns"]):
                assert role=="place" and prior is not None
                snap=previous[a]["snapshot"] if reverse else None
                mark,reload=lab.restore(lab.snapshot(d,"history",a,n),prior,snap)
                if reverse:prior=reload
                u["snapshot"]=mark
            key=fingerprint(prior) if prior is not None else "initial"
            if key in memory:
                old,trans=memory[key]
                same(old,prior)
                assert trans[3]["neutral"] and trans[3]["value"]==trans[3]["opening"]==0
                shared+=1
            else:
                trans=step(actor.author,unit,text,prior,a)
                run+=1
                if trans[3]["neutral"]:memory[key]=prior,trans
            r,nxt,score,stats=trans
            assert r["before"]==(key if prior is not None else None)
            u["history"].append(r)
            u["reads"].append(stats)
            # The examiner receives the actual result after producing the entire free answer.
            if role=="route":
                u["checks"].append(earlier.examiner(actor.author,score,scene["endpoint"]))
            state[a]=nxt
    assert run+shared==4*len(scene["turns"])
    return dict(task=pin(scene),conditions=groups,run=run,shared=shared)


def path(d,n,phase):
    assert phase in PHASES and 0<=n<144
    result=d/f"{phase}_{n}.json"
    assert result.resolve()==result
    return result


def verify(h,d,cfg,n,phase):
    i=cfg["seed"]
    baseline=before.sealed(before.folder(h,i),cfg["reference"],{},"coupled",n,"exam")
    base=baseline["proof"]["data"]
    doc=lab.sealed(path(d,n,phase))
    pr=doc["proof"]
    assert pr["n"]==n and pr["config"]==pin(cfg) and pr["parent"]==baseline["digest"]
    v=pr["record"]
    assert v["task"]==base["task"]
    control=v["conditions"]["coupled"]
    assert control["history"]==base["history"] and control["checks"]==base["checks"]
    assert [u["trace"]for u in control["reads"]]==[y["stamp"] for y in base["pulse"]]
    for a in ARMS:
        f=v["conditions"][a]
        assert sha(lab.snapshot(d,"history",a,n))==f["snapshot"]
        assert len(f["history"])==len(f["reads"])==len(base["history"])
        assert len(f["checks"])==len(base["checks"])
        for v0,t,x,y in zip(control["history"],control["reads"],f["history"],f["reads"],strict=True):
            assert v0["query"]==x["query"]
            if x["before"]==v0["before"]:
                assert x["internal"]==v0["internal"] and x["prob"]==v0["prob"]
                if t["neutral"]:assert x==v0 and y==t
                if a in ("opening","coupled"):assert t["baseline"]==y["baseline"]
                if a in ("value","coupled"):assert t["excitation"]==y["excitation"]
            if a in ("coupled","value"):assert not y["opening"]
            if a in ("coupled","opening"):assert not y["value"]
    return doc


def ready(h,d,cfg):
    return dict(config=cfg,tests=[verify(h,d,cfg,n,"check")["digest"]for n in TEST])


@torch.no_grad()
def run(h,i,phase):
    assert phase in PHASES
    rev=phase=="repeat"
    d=folders(h,i)
    guard(d,time.monotonic())
    cfg=config(h,i)
    latch=d/"ready.json"
    if phase!="check":assert read(latch)==ready(h,d,cfg)
    actor,receipt=grouped(lambda:lab.load(h,i,"returning","joint"))
    assert receipt["sha"]==cfg["reference"]["package"]
    initial=identity(actor)
    with before.cell.linked(actor,"coupled") as unit,sim.model.routed(actor.author.net,"slow"):
        schedule=list(range(144))[::-1 if rev else 1] if phase!="check" else list(TEST)
        for off in range(0,len(schedule),6):
            start,spent=time.monotonic(),0.
            for n in schedule[off:off+6]:
                guard(d,start,spent)
                dest=path(d,n,phase)
                past=verify(h,d,cfg,n,"exam")["proof"] if rev else None
                if not dest.exists():
                    t=time.monotonic()
                    native=before.sealed(before.folder(h,i),cfg["reference"],{},"coupled",n,"exam")
                    states=past["record"]["conditions"] if rev else None
                    z=fork(actor,unit,d,i,n,states)
                    proof=dict(config=pin(cfg),n=n,parent=native["digest"],record=z)
                    assert past is None or proof==past
                    save(dest,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-t))
                got=verify(h,d,cfg,n,phase)
                if past is not None:assert got["proof"]==past
                if n in TEST and phase!="check":assert got["proof"]==verify(h,d,cfg,n,"check")["proof"]
                spent+=got["seconds"]
            guard(d,start,spent)
            print("MISSORT",i,phase,off,round(spent,2),flush=True)
    assert initial==identity(actor) and cell.parent.offer is cell.ORIGINAL
    assert cfg["source"]==grouped(source)
    if phase=="check":
        expected=ready(h,d,cfg)
        if not latch.exists():save(latch,expected)
        assert read(latch)==expected


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
