"""CHORUS. Replay the full FOURFOLD exam and a new set of introductions."""
from pathlib import Path
import sys,time,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_fit as train
import chorus_cases as test
import fourfold_run as baseline
from chorus_fit import folder
import vocative_run as v
from fourfold_material import (identity,origin,fixed,setup,pin,sha,torch,read,save,
    fingerprint,guard,extract,verify,course,cell)
from livery_run import choice

ARMS=("together",*train.ARMS)
PANELS=(*baseline.PANELS,"new")
KEYS=dict(**baseline.KEYS,new=test.KEYS)


def request(p,j):
    if p=="new":return test.held(*KEYS[p][j])
    return baseline.request(p,j)


def cfg(h,i,record):
    marks={k:r["mark"]["file"]for k,r in record.items()}
    return dict(seed=i,script=sha(Path(__file__)),fit=pin(train.code()),source=origin(h,i),
          marks=marks,engine=str(torch.__version__))


def prior(h,i,p,j):
    assert p in baseline.PANELS
    d=baseline.folder(h,i)
    left,right=[read(d/(part+".json"))for part in ("exam","repeat")]
    assert left==right and pin(left["proof"])==left["hash"]
    cfg=left["proof"]["cfg"]
    aa,bb=[baseline.readone(d,p,j,cfg,k)for k in ("exam","repeat")]
    assert aa["data"]==bb["data"]and aa["mark"]==left["proof"]["parts"][p][j]
    return aa["data"]


def record_features(d,p,j,observations,rev):
    """Keep examiner-only held features for later frozen comparisons outside Git."""
    loc=d/f"testonly_{p}_{j}.pt"
    assert loc==loc.resolve()and len(observations)==4
    if not loc.exists():
        assert not rev
        tmp=d/f"item_{os.getpid()}_{time.time_ns()}.part"
        with tmp.open("xb") as f:
            torch.save([observations[n]for n in range(4)],f)
            f.flush()
            os.fsync(f.fileno())
        assert tmp.stat().st_size<5*2**20
        tmp.rename(loc)
    assert loc.stat().st_size<5*2**20
    saved=torch.load(loc,map_location="cpu",weights_only=True)
    assert len(saved)==4
    for n,(x,v)in enumerate(saved):
        a,b=observations[n]
        assert x.dtype==a.dtype and v.dtype==b.dtype
        assert torch.equal(x,a)and torch.equal(v,b)
    return sha(loc)


def sample(h,i,p,j,actor,basis,models,rev):
    q=request(p,j)
    vals={}
    scans={};observations={}
    pieces=work=0
    cached=baseline.baseline.cache(h,i,j)if p=="old"else None
    for n in v.order(range(4),rev):
        lines=[r[n]for r in q]
        if cached is None:
            signals,a,b=extract(actor.author,basis,lines)
            if j==0 and n==0:verify(actor.author,basis,lines,signals,a,b)
            pieces+=a;work+=b
            feat=(signals[0],None,signals[1])
        else:feat=cell.observed(cached[n],"middle")
        assert all(len(course.words(s))==l for s,l in zip(lines,feat[-1].sum(1).tolist(),strict=True))
        observations[n]=(feat[0].clone(),feat[2].clone())
        scans[n]=fingerprint(observations[n])
        vals[n]={a:choice(models[a],feat)for a in v.order(ARMS,rev)}
    y={a:[vals[n][a]for n in range(4)]for a in ARMS}
    if p!="new":
        reference=prior(h,i,p,j)
        assert reference["y"]["together"]==y["together"]
        assert [scans[n]for n in range(4)]==reference["signals"]
        assert (pieces,work)==(reference["pieces"],reference["padded"])
    archive=record_features(folder(h,i),p,j,observations,rev)
    return dict(y=y,archive=archive,text=pin(q),signals=[scans[n]for n in range(4)],pieces=pieces,padded=work)


def readone(d,p,j,config,phase):
    path=d/f"{p}_{phase}_{j}.json"
    assert path==path.resolve()
    rec=read(path)
    assert rec["panel"]==p and rec["index"]==j and rec["cfg"]==pin(config)
    assert pin(rec["data"])==rec["mark"]and rec["data"]["text"]==pin(request(p,j))
    saved=d/f"testonly_{p}_{j}.pt"
    assert saved==saved.resolve()and sha(saved)==rec["data"]["archive"]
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
            guard(d,t,5*2**20)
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
            if not z%4:print("CHORUS",i,phase,name,j,elapsed,flush=True)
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
