"""Precommitted FAIRWAY comparisons, preserving native spelling checks and TACK states."""
from pathlib import Path
from contextlib import nullcontext
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairway_cell as cell
import tack_shared as prior
from tack_shared import native,torch,save,read,setup,sha,pin,fingerprint,CHECK,N,path
from tack_run import parent,lab,PANELS
from fairway_cell import ARMS

ROOT="v2fairway29"


def place(h,i):
    assert h.is_dir() and h.resolve()==h and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and all(not(p/".git").exists() for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t,spent=0.):
    assert max(spent,time.monotonic()-t)<3600 and shutil.disk_usage(d).free>17*2**30+4*2**20
    assert sum(p.stat().st_size for p in d.iterdir() if p.is_file())+4*2**20<128*2**20


def stamp(h,i):
    cfg,history,models=native.stamp(h,i)
    original,shared=prior.locations(h,i)
    use_shared=all(path(shared,n,"repeat").is_file()for n in range(N))
    cases=[]
    for n in range(N):
        if use_shared:
            row=prior.block(shared,original,cfg,n,"repeat")
        else:
            row=prior.verified(original,n,"repeat",cfg)
        z=row["proof"]
        cases.append(dict(receipt=row["digest"],state=z["states"],answers=z["readings"]["direct"]))
    meta=dict(seed=i,pack=cfg["pack"],design=pin(cfg),net=cfg["controls"]["direct"]["params"],
              code=sha(Path(__file__)),drive=sha(Path(cell.__file__)),previous=sha(Path(prior.__file__)),
              decks=pin(cases),protocol="shared"if use_shared else "native")
    return meta,history,cases


def first(x,y):
    return next((j for j,(a,b)in enumerate(zip(x,y))if a!=b),
                min(len(x),len(y))if len(x)!=len(y)else -1)


def trial(actor,h,i,n,history,reference,reverse):
    rel=native.references(h,i,n,history)
    saved=native.states(actor,i,n,rel)
    key=fingerprint(saved)
    assert reference["state"]==key
    direction=-1 if reverse else 1
    out={}
    with native.before.cell.linked(actor,"coupled")as unit:
        for panel in PANELS[::direction]:
            state=saved["late"if panel=="late"else"early"]
            snap=fingerprint(state)
            order=native.item(i,n,panel)
            data=[None]*len(order)
            for idx in range(len(order))[::direction]:
                cue=order[idx]
                seen={}
                for a in ARMS[::direction]:
                    reply,_,scores,facts=cell.step(parent.step,fingerprint,actor.author,unit,cue[0],state,a)
                    assert reply["before"]==snap==fingerprint(state)
                    case=native.cases.trace.key(i)[2*n+int(cue[1]==3)]
                    r=native.examine(actor.author,reply,scores,case,cue)
                    u=reference["answers"][panel][idx]
                    if a=="direct":assert r==u
                    seen[a]=r,reply["ids"],reply["raw"],facts
                info={}
                for a in ARMS:
                    r,w,raw,facts=seen[a]
                    p,y,base,trace=seen["direct"]
                    assert trace["incoming"]==facts["incoming"]
                    if a=="direct" or not facts["entered"]:
                        assert trace["baseline"]==facts["baseline"] and trace["competition"]==facts["competition"]
                        assert r==p and w==y and raw==base
                    info[a]=dict(read=r,stats=facts,letters=pin(w),proposed=pin(raw),diff=first(y,w),attempt=first(base,raw))
                data[idx]=info
            out[panel]=data
    assert fingerprint(saved)==key
    return dict(states=key,reference=reference["receipt"],panels=out)


def checked(d,cfg,n,phase):
    record=lab.sealed(path(d,n,phase))
    q=record["proof"]
    assert (q["cfg"],q["n"])==(pin(cfg),n) and 0<record["seconds"]<3600
    assert set(q["panels"])==set(PANELS)
    assert (record["cost"] is None)==(phase=="check")
    if phase!="check":
        cost=record["cost"]
        assert 0<cost["saved"]<cost["steps"] and 0<cost["hits"]<cost["calls"]
        if n in CHECK:assert checked(d,cfg,n,"check")["proof"]==q
    if phase=="repeat":assert checked(d,cfg,n,"exam")["proof"]==q
    return record


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")and not sys.flags.optimize
    t=time.monotonic()
    d=place(h,i)
    guard(d,t)
    cfg,history,refs=stamp(h,i)
    actor,receipt=native.grouped(lambda:lab.load(h,i,"returning","joint"))
    assert receipt["sha"]==cfg["pack"] and fingerprint(actor.author.command.state_dict())==cfg["net"]
    original=native.identity(actor)
    if phase!="check":
        for j in CHECK:checked(d,cfg,j,"check")
    backwards=phase=="repeat"
    schedule=CHECK if phase=="check"else list(range(N))[::-1 if backwards else 1]
    total=0.
    with native.sim.model.routed(actor.author.net,"slow"):
        for n in schedule:
            dest=path(d,n,phase)
            if not dest.is_file():
                begin=time.monotonic()
                with (nullcontext()if phase=="check"else prior.common(actor.author.clock))as stats:
                    case=trial(actor,h,i,n,history,refs[n],backwards)
                proof=dict(n=n,cfg=pin(cfg),**case)
                if backwards:assert checked(d,cfg,n,"exam")["proof"]==proof
                if n in CHECK and phase=="exam":assert checked(d,cfg,n,"check")["proof"]==proof
                elapsed=time.monotonic()-begin
                guard(d,t,total+elapsed)
                save(dest,dict(proof=proof,digest=pin(proof),seconds=elapsed,cost=stats))
            total+=checked(d,cfg,n,phase)["seconds"]
            guard(d,t,total)
            print("FAIRWAY",i,phase,n,round(total,2),flush=True)
    assert native.identity(actor)==original and cell.old.parent.offer is cell.old.ORIGINAL
    assert issubclass(cell.Return,cell.old.Return)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
