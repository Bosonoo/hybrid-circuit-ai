"""GANGWAY. Optical desk on one Joint package. Only the adjacent excitation changes."""
from pathlib import Path
from contextlib import contextmanager
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bobstay_cell as wiring
import frontrow_run as original
import pilothouse_run as language
from frontrow_run import (load,identity,sha,pin,torch,read,save,setup,sim,cases,TOTAL,pictures,
                          fingerprint,uninterrupted,proof)

ROOT="v2gangway29"


def folder(h,i):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d==d.resolve()and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<2**30


def code():
    return dict(before=pin(original.code()),speech=pin(language.code()),run=sha(Path(__file__)),
                edge=sha(Path(wiring.edge.__file__)),checks=sha(Path(wiring.__file__)))


def config(h,i):
    ref=original.validated(h,i)
    m=read(original.folder(h,i)/"front.json")
    return dict(seed=i,pack=proof(h,i)["sha"],script=pin(code()),author=m["model"],controls=m["controls"],
          engine=str(torch.__version__),baseline=pin([r for r,a,b in ref]),n=TOTAL,mode="forward",
          deck=pin(pictures(i)),reference=m["reference"])


@contextmanager
def branch(actor,mode):
    assert mode in ("normal","forward")
    net=actor.author.net
    base=net.treadle
    assert not isinstance(base,wiring.edge.Link)
    before=identity(actor)
    names=list(map(id,net.parameters()))
    module=wiring.edge.Link(base,mode).eval()
    net["treadle"]=module
    assert list(map(id,net.parameters()))==names and not any(p.requires_grad for p in net.parameters())
    try:
        with sim.model.routed(net,"slow"):yield module
    finally:net["treadle"]=base
    assert identity(actor)==before


def leaf(d,j,phase):
    assert 0<=j<12 and phase in ("exam","repeat","neutral")
    p=d/f"{phase}_{j}.json"
    assert p.resolve()==p
    return p


def sealed(d,cfg,j,phase):
    q=read(leaf(d,j,phase))
    assert q["stamp"]==pin(q["proof"])
    y=q["proof"]
    assert y["config"]==pin(cfg)and y["j"]==j and y["task"]==pin(pictures(cfg["seed"])[j])
    assert y["arm"]==("normal"if phase=="neutral"else"forward")
    return q


def validated(h,i):
    d=folder(h,i)
    cfg=config(h,i)
    check=sealed(d,cfg,0,"neutral")
    assert check["proof"]["arm"]=="normal"and read(d/"verified.json")==dict(cfg=cfg,trial=check["stamp"])
    source=original.validated(h,i)[0][0]
    u=check["proof"]
    assert u["turns"]==source["turns"]and [r["reply"]for r in u["history"]]==source["control"]
    result=[]
    for j in range(12):
        a,b=[sealed(d,cfg,j,p)for p in ("exam","repeat")]
        assert a["proof"]==b["proof"]
        result.append((a,b))
    return cfg,result


def runvisit(actor,module,pixels,task,x,location,repeat):
    # Observer only. Neither command, expected endpoint nor history enters this hook.
    samples=[]
    def listener(_,args,out):
        v,last=args
        current=wiring.edge.excitation(v,last,module.mode)
        if not last.count_nonzero():assert not current.count_nonzero()
        samples.append((int(current.count_nonzero()),round(float(current.abs().max())*1.e6)))
    ident=module.register_forward_hook(listener)
    try:rows=uninterrupted(actor,pixels,task,location,repeat)
    finally:ident.remove()
    seal=pin(rows)
    assert samples and (module.mode!="normal"or not any(u for u,v in samples))
    # Separate post-visit examiner. Direct history sees no labels or simulator state.
    audit=[]
    state=None
    for _,prompt,layout in task["turns"]:
        z,state,scores=language.runline(actor.author,prompt,state)
        audit.append((z,scores.clone()))
    assert pin(rows)==seal
    traces=[z for z,s in audit]
    assert [e["query"]for e in traces]==[pin(text)for _,text in x["turns"]]
    checks=[language.examiner(actor.author,s,x["endpoint"])
            for (z,s),(role,prompt) in zip(audit,x["turns"],strict=True)if role=="route"]
    check,=checks
    return dict(turns=rows,history=traces,internal=check,observed=len(samples),nonzero=sum(u>0 for u,v in samples),
                maximum=max(v for u,v in samples),pulse=pin(samples))


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")
    check=phase=="check"
    repeat=phase=="repeat"
    d=folder(h,i)
    cfg=config(h,i)
    actor,rec=load(h,i,"returning","joint")
    pixels,ref=sim.atlas(h)
    assert rec["sha"]==cfg["pack"]and identity(actor)==cfg["author"]and ref==cfg["reference"]
    if check:wiring.test()
    else:assert read(d/"verified.json")==dict(cfg=cfg,trial=sealed(d,cfg,0,"neutral")["stamp"])
    stage="neutral"if check else phase
    label="normal"if check else "forward"
    with branch(actor,label)as module:
        for group in ((1,0)if repeat else(0,1)):
            t=time.monotonic()
            elapsed=0.
            for j in list(range(6*group,6*group+6))[::(-1 if repeat else 1)]:
                guard(d,t)
                task=pictures(i)[j]
                x=cases.deck(i)[cases.optical()[j]]
                path=leaf(d,j,stage)
                snap=d/("neutral.npz"if check else f"keys{j}.npz")
                if not path.exists():
                    t0=time.monotonic()
                    outcome=runvisit(actor,module,pixels,task,x,snap,repeat)
                    result=dict(config=pin(cfg),arm=label,j=j,task=pin(task),**outcome)
                    if repeat:assert result==sealed(d,cfg,j,"exam")["proof"]
                    if check:
                        r=original.validated(h,i)[0][0]
                        assert r["turns"]==result["turns"]and r["control"]==[q["reply"]for q in result["history"]]
                    save(path,dict(proof=result,seconds=time.monotonic()-t0,stamp=pin(result)))
                row=sealed(d,cfg,j,stage)
                if repeat:assert row["proof"]==sealed(d,cfg,j,"exam")["proof"]
                elapsed+=row["seconds"]
                guard(d,t)
                assert elapsed<3600
                print("GANGWAY",i,stage,j,row["proof"]["nonzero"],round(elapsed,2),flush=True)
                if check:
                    latch=d/"verified.json"
                    r=original.validated(h,i)[0][0]
                    q=row["proof"]
                    assert r["turns"]==q["turns"]and r["control"]==[u["reply"]for u in q["history"]]
                    proofrow=dict(cfg=cfg,trial=row["stamp"])
                    if not latch.exists():save(latch,proofrow)
                    assert read(latch)==proofrow
                    return
    assert identity(actor)==cfg["author"]
    if repeat:validated(h,i)


if __name__=="__main__":
    setup()
    for i in sys.argv[4:]:run(Path(sys.argv[1]),int(i),sys.argv[3])
