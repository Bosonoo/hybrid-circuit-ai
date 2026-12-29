"""CONTRALTO. Compare each individual decision from the same message and writer."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import contralto_fit as train
import lectern_signals as signal
import vocative_run as v
from contralto_material import (folder,identity,origin,fixed,setup,pin,sha,torch,read,save,
    fingerprint,guard,extract,verify,course,cell)
from livery_run import choice

ARMS=("original",*train.ARMS)
PANELS=("old","transfer","fresh")
KEYS=dict(old=tuple(range(9,12)),transfer=course.other.KEYS,fresh=course.KEYS)


def request(p,j):
    key=KEYS[p][j]
    if p=="old":return v.questions(v.panelnames()[key])
    return (course.other.task if p=="transfer"else course.held)(*key)


def cfg(h,i,record):
    marks={k:r["mark"]["file"]for k,r in record.items()}
    return dict(seed=i,script=sha(Path(__file__)),fit=pin(train.code()),source=origin(h,i),
          marks=marks,engine=str(torch.__version__))


def prior(h,i,p,j):
    if p=="old":
        d=h/"v2seesaw29"/str(i)
        receipt=read(d/"exam.json")
        other=read(d/"repeat.json")
        assert receipt["stamp"]==other["stamp"]==pin(receipt["proof"])==pin(other["proof"])
        a=v.receipt(d,receipt["cfg"],9+j,"exam")
        assert a["stamp"]==receipt["proof"]["parts"][9+j]
        return a["data"]["outputs"]["middlecov_4096"]
    assert p=="transfer"
    d=h/"v2fresnel29"/str(i)
    one=read(d/"exam.json");two=read(d/"repeat.json")
    assert one["stamp"]==two["stamp"]==pin(one["proof"])==pin(two["proof"])
    stamp=read(d/f"exam_{j}.json")
    assert one["proof"][j]==stamp["stamp"]==pin(stamp["data"])
    assert stamp["data"]["messages"]==pin(request(p,j))
    return stamp["data"]["y"]["middlecov"]


def cache(h,i,j):
    d=signal.folder(h,i)
    mark=read(d/"check.json")
    x=read(v.folder(h,i)/"exam.json")
    assert x["stamp"]==pin(x["proof"])==mark["cfg"]["exam"]
    assert mark["cfg"]["code"]==sha(Path(signal.__file__))and mark["n"]==144
    part=v.receipt(v.folder(h,i),x["cfg"],j+9,"exam")
    assert x["proof"]["parts"][j+9]==part["stamp"]
    groups,_=signal.checked(d,j+9,mark["cfg"],part["data"])
    return groups


def sample(h,i,p,j,actor,basis,models,rev):
    q=request(p,j)
    vals={}
    scans={}
    pieces=work=0
    cached=cache(h,i,j)if p=="old"else None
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
        vals[n]={a:choice(models[a],feat)for a in v.order(ARMS,rev)}
    y={a:[vals[n][a]for n in range(4)]for a in ARMS}
    if p!="fresh":assert y["original"]==prior(h,i,p,j)
    return dict(y=y,text=pin(q),signals=[scans[n]for n in range(4)],pieces=pieces,padded=work)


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
            if not z%4:print("CONTRALTO",i,phase,name,j,elapsed,flush=True)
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
