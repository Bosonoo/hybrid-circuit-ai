"""Replay only the pre-expression decision paths of Opening and compare with Returning."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pendulum_run as full
from pendulum_run import (fit,order,ref,torch,setup,read,sha,pin,fingerprint,ARMS,
                          lab,grouped,identity,sim,save,CALIBRATION)

ROOT="v2hourglass29"


def place(h,i):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and all(not(p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t,extra=0):
    assert time.monotonic()-t<7200 and shutil.disk_usage(d).free>17*2**30+extra
    assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())+extra<128*2**20


def stamp(h,i):
    assert order.audit(i)==full.STAMP
    assert fit.STAMP[i-1]==pin(order.cases.audit(i))
    models={}
    links={}
    for k in ARMS:
        m,record=fit.load(h,i,k)
        assert not m.training and not any(p.requires_grad for p in m.parameters())
        models[k]=m
        links[k]=dict(weights=fingerprint(m.state_dict()),record=pin(record))
    actor,origin=grouped(lambda:lab.load(h,i,"opening","joint"))
    assert fingerprint(actor.author.command.state_dict())==links["direct"]["weights"]
    settings=dict(seed=i,pack=origin["sha"],net=links,deck=full.STAMP,code=sha(Path(__file__)),
                 original=sha(Path(full.__file__)),history=sha(Path(ref.__file__)),protocol=pin(fit.code()),
                 exam=sha(Path(order.__file__)),prior=sha(Path(full.prior.__file__)),engine=str(torch.__version__))
    return settings,actor,models


def contact(author,i,n,reverse):
    bank=author.net.floor.initial(1)
    state=bank,ref.desk.cell.empty(bank)
    extra=None
    history=[]
    for k,(role,text)in enumerate(ref.deck(i)[n]["turns"]):
        before=fingerprint(state)
        got,new=ref.signal(author,text,state)
        if ref.cases.fork(i,n)and k==1:
            assert role=="story"
            extra=ref.contest(author,state,i,n//4,got,reverse)
        assert fingerprint(state)==before
        history.append(got)
        state=new
    return dict(n=n,history=history,extra=extra)


def matches(source,other):
    return {k:v for k,v in source.items()if k!="prior"}==other


def compare(h,i,cfg,queries,accounts,phase):
    d=h/fit.ROOT/str(i)
    path=d/(phase+".json")
    assert d.resolve()==d and path.resolve()==path
    if not path.is_file():
        assert i!=1
        return None
    refpath=h/ref.ROOT/str(i)
    assert refpath.resolve()==refpath
    a=lab.sealed(refpath/"exam.json")
    b=lab.sealed(refpath/"repeat.json")
    assert a["proof"]==b["proof"]
    parent=lab.sealed(path)
    other=parent["proof"]
    expected=other["cfg"]
    assert all(cfg[k]==expected[k] for k in ("net","deck","seed","exam","engine"))
    assert cfg["original"]==expected["code"] and cfg["protocol"]==expected["config"]
    assert a["digest"]==expected["parent"]and cfg["pack"]!=expected["pack"]
    assert len(queries)==len(a["proof"]["items"])==144
    for x,y in zip(a["proof"]["items"],queries,strict=True):
        assert matches(x,y),y["n"]
    assert other["accounts"]==accounts
    return dict(companion=expected["pack"],native=a["digest"],reference=parent["digest"],
                same=pin(accounts),signals=pin(queries),visits=len(queries),
                trials=sum(len(entry["records"])for entry in accounts))


def checked(d,cfg,phase):
    r=lab.sealed(d/(phase+".json"))
    z=r["proof"]
    assert z["cfg"]==cfg and len(z["queries"])==144 and 0<r["seconds"]<7200
    assert tuple(q["j"]for q in z["accounts"])==(CALIBRATION if phase=="check"else tuple(range(24)))
    if phase!="check":
        baseline=checked(d,cfg,"check")["proof"]
        assert baseline==dict(cfg=cfg,queries=z["queries"],accounts=[z["accounts"][j]for j in CALIBRATION])
    if phase=="repeat":assert checked(d,cfg,"exam")["proof"]==z
    return r


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")and not sys.flags.optimize
    start=time.monotonic()
    d=place(h,i)
    guard(d,start,42*2**20)
    cfg,actor,models=stamp(h,i)
    first=identity(actor)
    backwards=phase=="repeat"
    step=-1 if backwards else 1
    ids=CALIBRATION if phase=="check"else tuple(range(24))
    timing=dict.fromkeys(("front",*order.ARMS),0)
    logs={}
    queries=[None]*144
    with sim.model.routed(actor.author.net,"slow"):
        for n in range(144)[::step]:
            queries[n]=contact(actor.author,i,n,backwards)
        print("HOURGLASS",i,phase,"pre-contact",pin(queries)[:12],round(time.monotonic()-start,1),flush=True)
        for j in ids[::step]:
            logs[j]=full.trial(actor.author,models,queries,i,j,step,timing)
            guard(d,start,42*2**20)
            if len(logs)%4==0:print("HOURGLASS",i,phase,j,round(time.monotonic()-start,1),flush=True)
    assert first==identity(actor)
    assert all(cfg["net"][a]["weights"]==fingerprint(m.state_dict())for a,m in models.items())
    accounts=[logs[j]for j in ids]
    content=dict(cfg=cfg,queries=queries,accounts=accounts)
    if phase!="check":
        assert checked(d,cfg,"check")["proof"]==dict(cfg=cfg,queries=queries,accounts=[logs[j]for j in CALIBRATION])
    if backwards:assert checked(d,cfg,"exam")["proof"]==content
    dest=d/(phase+".json")
    guard(d,start,42*2**20)
    assert dest.resolve()==dest
    if not dest.exists():save(dest,dict(proof=content,digest=pin(content),seconds=time.monotonic()-start,ns=timing))
    assert checked(d,cfg,phase)["proof"]==content
    guard(d,start)
    proof=compare(h,i,cfg,queries,accounts,phase)
    print("HOURGLASS",i,phase,pin(content)[:12],round(time.monotonic()-start,1),proof,flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
