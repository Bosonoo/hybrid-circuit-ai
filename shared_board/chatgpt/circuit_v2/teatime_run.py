"""TEATIME. No user data, device adapters, answer provision or transcript reuse."""
from contextlib import contextmanager
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hourhand_run as desk
import teatime_cases as cases
from hourhand_run import hear,identity,sim,sha,pin,torch,save,setup,fingerprint
from teatime_cases import ARMS,ROLES,deck

ROOT="v2teatime30"
STAMP="60eb0f1ddb59b0981c9f2a789adf30c021ec422cea94bd097feb2cc92fd31ff5"
CAL=2


def folder(h,i):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and all(not (p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,previous=0.):
    assert shutil.disk_usage(d).free>=17*2**30+1024**2 and max(time.monotonic()-t,previous)<3600
    assert sum(x.stat().st_size for x in d.iterdir()if x.is_file())<127*2**20


def location(d,arm,j,stage):
    assert arm in ARMS and stage in ("exam","repeat","state") and j in range(16)
    p=d/(f"{arm}_{j}_{stage}"+(".pt"if stage=="state"else".json"))
    assert p.resolve()==p
    return p


def config(h,i):
    assert cases.audit()==STAMP
    parent,models,_=desk.config(h,i)
    n=CAL
    r,=[v for v in hear.rows("records","intermission")if v["seed"]==i and v["n"]==n and v["arm"]=="coupled"]
    base=hear.folder(h,i)
    q,t=[hear.lab.sealed(hear.path(base,"coupled",n,s)) for s in ("exam","repeat")]
    assert q["proof"]==t["proof"] and q["digest"]==r["digest"]
    x=hear.deck(i)[n]
    assert q["proof"]["data"]["task"]==pin(x)
    cfg=dict(deck=STAMP,script=sha(Path(__file__)),intake=sha(Path(cases.__file__)),
             seed=i,pack=parent["pack"],source=pin(parent),parent=sha(Path(desk.__file__)),
             author=parent["author"],before=r["digest"],engine=str(torch.__version__),
             direct=parent["reader"]["direct"]["weights"],turn=parent["reader"]["turn"]["weights"])
    return cfg,models,q["proof"]["data"]["history"]


@contextmanager
def link(actor,models,a,cfg):
    assert identity(actor)==cfg["author"]and a in ARMS
    if a=="free":
        # Same deposits and everything else, no added prime or lexical interventions.
        assert actor.author.variant=="joint"
        actor.author.variant="write"
        try:yield
        finally:actor.author.variant="joint"
    else:
        m=models[a]
        assert fingerprint(m.state_dict())==cfg[a]
        with desk.linked(actor,m,a)as (_,stamp):
            if a=="direct":assert stamp==cfg["author"]
            yield
        assert fingerprint(m.state_dict())==cfg[a]
    assert identity(actor)==cfg["author"]


def history(author,turns,path=None,stamp=None):
    state=None
    log=[]
    for t,message in enumerate(turns):
        if path is not None and t==5:
            saved,resume=hear.lab.restore(path,state,stamp)
            if stamp is not None:state=resume
        z,state,_=hear.earlier.runline(author,message,state)
        assert z["query"]==pin(message)
        assert z["before"]==(log[-1]["reply"]["state"]if log else None)
        if author.variant=="write":assert z["quiet"]==z["route"]==0.
        log.append(z)
    return dict(log=log,saved=saved if path is not None else "none")


def sealed(d,cfg,a,j,stage):
    r=hear.lab.sealed(location(d,a,j,stage))
    v=r["proof"]
    assert (v["cfg"],v["arm"],v["j"])==(pin(cfg),a,j)
    assert len(v["log"])==len(ROLES) and 0<r["seconds"]<3600
    assert sha(location(d,a,j,"state"))==v["saved"]
    for k,(message,z) in enumerate(zip(deck()[j],v["log"],strict=True)):
        assert z["before"]==(v["log"][k-1]["reply"]["state"] if k else None)
        assert z["query"]==pin(message) and z["reply"]["pieces"]==len(z["ids"])==len(z["raw"])
    return r

@torch.no_grad()
def run(h,i,stage):
    assert stage in ("check","exam","repeat") and not sys.flags.optimize
    d=folder(h,i)
    t=time.monotonic()
    guard(d,t)
    cfg,models,prior=config(h,i)
    actor,rec=hear.grouped(lambda:hear.lab.load(h,i,"returning","joint"))
    assert cfg["pack"]==rec["sha"] and cfg["author"]==identity(actor)
    for group in deck():
        for text in group:
            actor.author.lex.ids(text)
            actor.author.surface.parse(text)
    mark=d/"check.json"
    assert mark.resolve()==mark
    step=-1 if stage=="repeat"else 1
    with sim.model.routed(actor.author.net,"slow"):
        if stage=="check":
            with link(actor,models,"direct",cfg):
                plain=[s for _,s in hear.deck(i)[CAL]["turns"]]
                assert history(actor.author,plain)["log"]==prior
            guard(d,t)
            if not mark.exists():save(mark,dict(proof=cfg,digest=pin(cfg),seconds=time.monotonic()-t))
            print("TEATIME",i,stage,len(prior),pin(cfg),flush=True)
        assert hear.lab.sealed(mark)["proof"]==cfg
        if stage=="check":return
        for a in ARMS[::step]:
            with link(actor,models,a,cfg):
                start=time.monotonic()
                total=0.
                for j in range(len(deck()))[::step]:
                    guard(d,start,total)
                    dest=location(d,a,j,stage)
                    old=sealed(d,cfg,a,j,"exam")["proof"]if step<0 else None
                    if not dest.exists():
                        begin=time.monotonic()
                        v=history(actor.author,deck()[j],location(d,a,j,"state"),old["saved"] if old else None)
                        item=dict(cfg=pin(cfg),arm=a,j=j,**v)
                        assert not old or item==old
                        save(dest,dict(proof=item,digest=pin(item),seconds=time.monotonic()-begin))
                    result=sealed(d,cfg,a,j,stage)
                    assert not old or result["proof"]==old
                    if (j%2==1)==(step==1):
                        other=sealed(d,cfg,a,j-step,stage)["proof"]
                        assert result["proof"]["log"][:3]==other["log"][:3]
                    total+=result["seconds"]
                    guard(d,start,total)
                    print("TEATIME",i,a,stage,j,round(total,1),flush=True)
    assert identity(actor)==cfg["author"]


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
