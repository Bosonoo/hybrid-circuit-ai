"""SEATING. Deterministic local fit, answer evaluation and fresh-process replay."""
from pathlib import Path
import sys
import time
import json
import hashlib
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seating_learn as alg
import seating_cases as task
import sourcebookr_run as revised
import sourcebook_run as prior
import sourcebook_exam as judge
from sourcebook_learn import body

KINDS=(*revised.KINDS,*alg.KINDS)

LOCK="eb25a24dceff901f38abf50aeb7c51ec1cbf6836d5f26fe3b61201d819495cc3"
CODE=(*revised.CODE,"seating_cases","seating_learn","seating_run")


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def keep(path,data):
    if not path.exists():
        start=path.with_suffix(".partial")
        start.write_text(json.dumps(data,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
        assert not path.exists()
        start.rename(path)
    assert read(path)==data
    return digest(path)


def read(p):
    return json.loads(p.read_bytes())


def directory(home,seed,kind):
    assert kind in KINDS and seed in (1,2,3)
    return home/("v2seating"+kind+str(seed))


def config(seed,kind):
    return dict(seed=seed,kind=kind,base=task.SEED,course=task.SEED+seed*2677,lock=LOCK,
           seed_init=task.SEED+700+seed,shuffle=task.SEED+seed*8153 if kind.endswith("sham") or kind=="shuffle" else 0,
           files={f:digest(Path(__file__).with_name(f+".py")) for f in CODE},
           dimensions=[body.LIMIT,body.DIM,body.LEX,body.ROWS,body.CODE],
           steps=task.UPDATES,batch=task.BATCH,lr=.003,clip=1.,pairs=task.PAIRS,
           controls=list(judge.ARMS),torch=str(torch.__version__),numpy=str(alg.np.__version__))


def numbers(net):
    return dict(parameters=sum(p.numel() for p in net.parameters()),controller=net.width,
                state=sum(x.numel() for x in net.empty(1)),surfaces=body.LIMIT)


def restore(p,seed,kind,meta):
    assert digest(p/"net.pt")==meta["weights"]
    net=alg.build(alg.BASE.get(kind,kind),seed)
    net.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True),strict=True)
    assert numbers(net)==meta["size"]
    return net.eval()


def verify(p,meta,stored):
    assert meta["config"]==digest(p/"settings.json")
    assert stored["fit"]==digest(p/"fit.json")
    assert stored["summary"]=={k:judge.summarize(stored["results"][k]) for k in task.PANELS}
    return dict(result=digest(p/"result.json"),replayed=len(task.PANELS)*2*task.PAIRS,
            fit=digest(p/"fit.json"),weights=meta["weights"])


def run(home,seed,kind,stage):
    assert stage in ("train","restart") and sys.flags.isolated and not sys.flags.optimize
    configure()
    assert task.check()==LOCK
    p=directory(home,seed,kind)
    p.mkdir(exist_ok=True)
    cfg=config(seed,kind)
    seal=keep(p/"settings.json",cfg)
    original=None
    if kind in revised.KINDS:
        ref=prior if kind in prior.alg.KINDS else revised
        parent=ref.directory(home,seed,kind)
        before=read(parent/"fit.json")
        original=read(parent/"result.json")
        assert read(parent/"restart.json")==ref.verify(parent,before,original)
        assert read(parent/"settings.json")==ref.config(seed,kind)
        net=ref.restore(parent,seed,kind,before)
        meta=dict(config=seal,weights=before["weights"],size=numbers(net),seconds=0.,
                 inherited=digest(parent/"restart.json"),curve=[])
        keep(p/"fit.json",meta)
    elif stage=="train" and not (p/"fit.json").exists():
        t=time.monotonic()
        net,loss=alg.fit(kind,seed)
        seconds=time.monotonic()-t
        if not (p/"net.pt").exists():
            temporary=p/"fit.partial.pt"
            torch.save(net.state_dict(),temporary)
            temporary.rename(p/"net.pt")
        meta=dict(config=seal,weights=digest(p/"net.pt"),size=numbers(net),
                  seconds=seconds,curve=loss)
        copy=restore(p,seed,kind,meta)
        assert all(torch.equal(x,y) for x,y in zip(net.parameters(),copy.parameters(),strict=True))
        keep(p/"fit.json",meta)
        print(kind,seed,round(seconds,1),meta["size"],round(loss[-1]["loss"],5))
    else:
        meta=read(p/"fit.json")
        net=restore(p,seed,kind,meta)
    assert meta["config"]==seal
    rows={}
    for panel in task.PANELS if stage=="train" else reversed(task.PANELS):
        rows[panel]=judge.exam(net,task.held(panel))
    if original is not None:
        assert all(rows[k]==v for k,v in original["results"].items())
    out=dict(fit=digest(p/"fit.json"),results=rows,
             summary={k:judge.summarize(rows[k]) for k in task.PANELS})
    if stage=="restart":
        assert read(p/"result.json")==out
    keep(p/"result.json",out)
    info=verify(p,meta,out)
    if stage=="restart":
        keep(p/"restart.json",info)
    print(kind,seed,stage,[r["history_pairs"] for r in out["summary"].values()])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
