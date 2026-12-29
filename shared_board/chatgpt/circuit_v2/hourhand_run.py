"""HOURHAND. A single live actor. Optical input and simulated keyboard, followed by independent scoring."""
from contextlib import contextmanager,nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intermission_screen as original
import pendulum_run as study
import hourhand_cases as cases
from intermission_screen import (visit,check_arrays,read,sha,pin,sim,cell,setup,save,identity,torch,hear)
from hourhand_cases import ARMS,PANELS,screen,case
from pendulum_fit import fingerprint

ROOT="v2hourhand29"
STAMP="17f8b6e72d7448aa0b1ecbe8a4db38c8dc380528d78d13274a1a454f984ccb0f"


def folder(h,i):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t,total=0.):
    assert max(time.monotonic()-t,total)<3600 and shutil.disk_usage(d).free>17*2**30+2*2**20
    assert sum(f.stat().st_size for f in d.iterdir() if f.is_file())+2*2**20<384*2**20


def path(d,p,j,a,phase):
    assert p in PANELS and 0<=j<12 and a in ARMS and phase in ("check","desk","restore","keys","trial")
    if phase in ("check","trial"):assert (p,j,a)==("prior",0,"direct")
    ext="npz" if phase in ("keys","trial")else "json"
    loc=d/f"{p}_{j}_{a}_{phase}.{ext}"
    assert loc.resolve()==loc
    return loc


def config(h,i):
    assert cases.audit(i)==STAMP
    cfg,reference=original.restored(h,i)
    receipt,models,_=study.stamp(h,i)
    assert cfg["pack"]==receipt["pack"]
    d=study.place(h,i)
    paired=[study.lab.sealed(d/(p+".json")) for p in ("exam","repeat")]
    assert paired[0]["proof"]==paired[1]["proof"] and paired[0]["proof"]["cfg"]==receipt
    hit,=[v for v in hear.rows("runs","pendulum")if v["seed"]==i]
    assert paired[0]["digest"]==hit["exam"]==hit["repeat"]
    return dict(seed=i,source=pin(cfg),pack=cfg["pack"],reference=cfg["reference"],author=cfg["author"],
                deck=STAMP,course=hit["exam"],code=sha(Path(__file__)),engine=str(torch.__version__),
                cases=sha(Path(cases.__file__)),reader=receipt["net"],suite=pin(ARMS),
                earlier=pin([a["stamp"]for a,_ in reference])),models,[a["proof"]for a,_ in reference]


@contextmanager
def linked(actor,model,a):
    """Own computation and voluntary contact only. The word-induced cut holds parameters fixed."""
    assert a in ARMS and not model.training and not any(v.requires_grad for v in model.parameters())
    author=actor.author
    source=author.command
    old=identity(actor)
    try:
        author.command=model
        kept=identity(actor)
        op=patch.object(model,"forward",partial(model.forward,drop_phase=True))if a=="cut"else nullcontext()
        with op,cell.linked(actor,"coupled")as unit:
            yield unit,kept
        assert identity(actor)==kept
    finally:
        author.command=source
    assert identity(actor)==old


def same(q,reference):
    for k in ("core","snapshot","turns","history","internal","observed","nonzero",
              "maximum","pulse","task","saved_gain"):
        assert q[k]==reference[k],k


def before(q,other,i,j):
    n=next(idx for idx,(r,_)in enumerate(case(i,"next",j)["turns"])if r=="withdraw")
    assert n>0
    for tag in ("history","turns"):
        assert q[tag][:n]==other[tag][:n]
    return n


def sealed(d,cfg,p,j,a,phase):
    loc=path(d,p,j,a,phase)
    record=study.lab.sealed(loc)
    z=record["proof"]
    assert 0<record["seconds"]<3600
    assert (z["p"],z["j"],z["arm"],z["cfg"])==(p,j,a,pin(cfg))
    assert z["task"]==pin(screen(cfg["seed"],p,j))
    target=path(d,p,j,a,"trial"if phase=="check"else "keys")
    for k,v in check_arrays(target,z["turns"]).items():assert z[k]==v
    if phase=="restore":assert z==sealed(d,cfg,p,j,a,"desk")["proof"]
    return record


def inspect(actor,unit,cfg,i,p,j,a,location,pixels,replay,model):
    task=screen(i,p,j)
    output,scores=visit(actor,unit,pixels,task,location,replay)
    c=case(i,p,j)
    check,=[hear.earlier.examiner(actor.author,s,c["endpoint"])
            for s,(role,_)in zip(scores,c["turns"],strict=True)if role=="route"]
    assert all(o["reply"]["state"]==v["before"] for o,v in zip(output["history"],output["history"][1:]))
    return dict(cfg=pin(cfg),p=p,j=j,arm=a,task=pin(task),model=model,internal=check,**output)


@torch.no_grad()
def run(h,i,phase,p):
    assert not sys.flags.optimize and phase in ("check","desk","restore") and p in PANELS
    first=phase=="check"
    replay=phase=="restore"
    d=folder(h,i)
    guard(d,time.monotonic())
    cfg,models,reference=config(h,i)
    if first:assert p=="prior"
    else:same(sealed(d,cfg,"prior",0,"direct","check")["proof"],reference[0])
    parent,source=hear.grouped(lambda:original.base.load(h,i,"returning","joint"))
    actor=cell.Screen(parent.author,parent.hand,parent.port)
    assert source["sha"]==cfg["pack"] and identity(actor)==cfg["author"]
    pixels,atlas=sim.atlas(h)
    assert atlas==cfg["reference"]
    step=-1 if replay else 1
    with sim.model.routed(actor.author.net,"slow"):
        for a in (("direct",)if first else ARMS[::step]):
            key="turn"if a=="cut"else a
            model=models[key]
            assert fingerprint(model.state_dict())==cfg["reader"][key]["weights"]
            with linked(actor,model,a) as (unit,instance):
                if a=="direct":assert instance==cfg["author"]
                for block in ([0]if first else [0,1][::step]):
                    t,total=time.monotonic(),0.
                    for j in ([0]if first else range(6*block,6*block+6)[::step]):
                        dest=path(d,p,j,a,phase)
                        location=path(d,p,j,a,"trial"if first else "keys")
                        if replay:sealed(d,cfg,p,j,a,"desk")
                        if not dest.is_file():
                            start=time.monotonic()
                            z=inspect(actor,unit,cfg,i,p,j,a,location,pixels,replay,instance)
                            if p=="prior"and a=="direct":same(z,reference[j])
                            if p=="change":before(z,sealed(d,cfg,"next",j,a,"desk")["proof"],i,j)
                            if replay:assert z==sealed(d,cfg,p,j,a,"desk")["proof"]
                            elapsed=time.monotonic()-start
                            guard(d,t,total+elapsed)
                            save(dest,dict(proof=z,digest=pin(z),seconds=elapsed))
                        r=sealed(d,cfg,p,j,a,phase)
                        z=r["proof"]
                        assert z["model"]==instance
                        if p=="prior"and a=="direct":same(z,reference[j])
                        if p=="change":before(z,sealed(d,cfg,"next",j,a,"desk")["proof"],i,j)
                        total+=r["seconds"]
                        guard(d,t,total)
                        print("HOURHAND",i,p,phase,a,j,len(z["turns"]),round(total,1),flush=True)
    assert identity(actor)==cfg["author"]


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2],sys.argv[4])
