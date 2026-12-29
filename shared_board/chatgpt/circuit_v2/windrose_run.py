"""WINDROSE. Reproduce frozen questions and intervene on the direction of propagation."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import windrose_fit as train
from windrose_fit import folder,guard
import contralto_run as baseline
import vocative_run as v
import fourfold_cases as course
from contralto_material import (identity,origin,fixed,setup,pin,sha,torch,read,save,
    fingerprint,extract,verify,cell)
from livery_run import choice

ARMS=("crossed",*train.ARMS)
PANELS=("old","transfer","fresh","confirm")
KEYS=dict(**baseline.KEYS,confirm=course.KEYS)


def request(p,j):
    if p=="confirm":return course.held(*KEYS[p][j])
    return baseline.request(p,j)


def cfg(h,i,record):
    marks={k:r["mark"]["file"]for k,r in record.items()}
    return dict(seed=i,script=sha(Path(__file__)),fit=pin(train.code()),source=origin(h,i),
          questions=pin(course.audit()),marks=marks,engine=str(torch.__version__))


def prior(h,i,p,j):
    assert p in baseline.PANELS
    d=baseline.folder(h,i)
    left,right=[read(d/(part+".json"))for part in ("exam","repeat")]
    assert left==right and pin(left["proof"])==left["hash"]
    cfg=left["proof"]["cfg"]
    aa,bb=[baseline.readone(d,p,j,cfg,k)for k in ("exam","repeat")]
    assert aa["data"]==bb["data"]and aa["mark"]==left["proof"]["parts"][p][j]
    return aa["data"]


def probe(net,feat):
    x,_,valid=feat
    rank=net(feat)[0]
    pause=((torch.arange(x.size(1))%4)==3)[None,:]*.75*valid
    cut=net(feat,cut=True)[0]
    elapsed=net(feat,pause=pause)[0]
    z=net.local(x).tanh()*valid[:,:,None]
    factors=net.sweep(x,valid,z,measure=True)
    allowed=train.cell.passage(x,valid,net.steps,net.style)
    usable=torch.zeros_like(valid)
    usable[:,1:-1]=(allowed.diagonal(-1,1,2)[:,:-1]>0)&(allowed.diagonal(-1,1,2)[:,1:]>0)
    negatives=cosine=0
    for k,(rho,angle)in enumerate(factors):
        on=usable.flip(1)if k else usable
        negatives+=int(((rho<0)&on).sum())
        if angle is not None:cosine+=int(((angle.cos()<0)&on).sum())
    assert all(v.isfinite().all()for v in (rank,cut,elapsed))
    return dict(wins=rank.argmax(1).tolist(),cut=cut.argmax(1).tolist(),pause=elapsed.argmax(1).tolist(),
                n=2*int(usable.sum()),negative=negatives,opposite=cosine)


def sample(h,i,p,j,actor,basis,models,rev):
    q=request(p,j)
    vals={}
    scans={}
    probes={}
    pieces=work=0
    cached=baseline.cache(h,i,j)if p=="old"else None
    for n in v.order(range(4),rev):
        lines=[r[n]for r in q]
        if cached is None:
            signals,a,b=extract(actor.author,basis,lines)
            if j==0 and n==0:verify(actor.author,basis,lines,signals,a,b)
            pieces+=a;work+=b
            feat=(signals[0],None,signals[1])
        else:feat=cell.observed(cached[n],"middle")
        assert all(len(course.words(s))==l for s,l in zip(lines,feat[-1].sum(1).tolist(),strict=True))
        scans[n]=fingerprint((feat[0],feat[2]))
        probes[n]={a:probe(models[a],feat)for a in v.order(train.ARMS,rev)}
        vals[n]={a:choice(models[a],feat)for a in v.order(ARMS,rev)}
    y={a:[vals[n][a]for n in range(4)]for a in ARMS}
    if p!="confirm":
        reference=prior(h,i,p,j)
        assert reference["y"]["crossed"]==y["crossed"]
        assert [scans[n]for n in range(4)]==reference["signals"]
        assert (pieces,work)==(reference["pieces"],reference["padded"])
    extra={a:[probes[n][a]for n in range(4)]for a in train.ARMS}
    assert all(row["wins"]==[u[0]for u in y[a][n]]for a in train.ARMS for n,row in enumerate(extra[a]))
    return dict(y=y,probes=extra,text=pin(q),signals=[scans[n]for n in range(4)],pieces=pieces,padded=work)


def readone(d,p,j,config,phase):
    path=d/f"{p}_{phase}_{j}.json"
    assert path==path.resolve()
    rec=read(path)
    assert rec["panel"]==p and rec["index"]==j and rec["cfg"]==pin(config)
    assert pin(rec["data"])==rec["mark"]and rec["data"]["text"]==pin(request(p,j))
    return rec


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    d=folder(h,i)
    models,logs=train.weights(h,i)
    config=cfg(h,i,logs)
    actor,p=fixed(h,i,config["source"])
    by={}
    for name in v.order(PANELS,rev):
        t=time.monotonic()
        elapsed=0
        for z,j in enumerate(v.order(range(len(KEYS[name])),rev)):
            path=d/f"{name}_{phase}_{j}.json"
            assert path==path.resolve()
            guard(d,t)
            initial=readone(d,name,j,config,"exam")if rev else None
            if not path.exists():
                start=time.monotonic()
                record=sample(h,i,name,j,actor,p,models,rev)
                if rev:assert record==initial["data"]
                save(path,dict(panel=name,index=j,cfg=pin(config),data=record,
                     mark=pin(record),ms=round(1000*(time.monotonic()-start))))
            row=readone(d,name,j,config,phase)
            if rev:assert row["data"]==initial["data"]
            by[name,j]=row["mark"]
            elapsed+=row["ms"]
            if not z%4:print("WINDROSE",i,phase,name,j,elapsed,flush=True)
            assert elapsed<3600000
            guard(d,t)
    assert identity(actor)==config["source"]["actor"]
    assert all(fingerprint(models[a].state_dict())==logs[a]["rows"][-1]["model"]for a in models)
    body=dict(cfg=config,parts={n:[by[n,j]for j in range(len(KEYS[n]))]for n in PANELS})
    dest=d/(phase+".json")
    if not dest.exists():save(dest,dict(proof=body,hash=pin(body)))
    assert read(dest)["proof"]==body
    if rev:assert read(dest)==read(d/"exam.json")


if __name__=="__main__":
    setup()
    for s in sys.argv[3:]:run(Path(sys.argv[1]),int(s),sys.argv[2])
