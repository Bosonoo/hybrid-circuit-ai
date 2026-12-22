"""INTENTLINE. One frozen reaction to changes of the internal request current."""
from pathlib import Path
import sys
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import json
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intentline_cases as cases
import scriptorium_run as old
from scriptorium_run import digest,read,signature,Monitor,fingerprint
from intentline_cases import PANELS,LEVELS,SALT,N,LIMIT

LOCK="57b975dd689b3f99d61b8ea253b011d581ff6e7dd1e4382cd7574dff4e0223e6"
FILES=(*old.FILES,"intentline_cases","intentline_run","longview_cell")
COURSE="early"
ENGINE="graph"


def folder(h,a,i):
    return h/("v2intentline"+a+str(i))


def baseline(h,a,i):
    return old.folder(h,a,i,COURSE,ENGINE)


def keep(p,r):
    if not p.exists():
        with p.open("xb") as f:
            f.write(json.dumps(r,sort_keys=True,allow_nan=False).encode())
    assert read(p)==r
    return digest(p)


def roll(i,p,d):
    if p in PANELS[:2]:
        return old.rolls(i,p,d)[:LIMIT]
    g=torch.Generator().manual_seed(SALT+307*i+1009*PANELS.index(p)+13691*d)
    return torch.rand((LIMIT,N),dtype=torch.float64,generator=g)


def setup(h,a,i,take=read):
    root=baseline(h,a,i)
    base=take(root/"settings.json")
    restart=take(root/"restart.json")
    assert base["hold"]==cases.original.lock() and base["course"]==COURSE
    assert restart["setup"]==digest(root/"settings.json")
    for p in PANELS[:2]:
        rec=take(root/(p+".json"))
        assert restart["parts"][p]==old.m.receipt(root/(p+".json"),rec)
        assert rec["settings"]==restart["setup"] and rec["proof"]==digest(root/(p+".private"))
    return dict(actor=a,seed=i,course=COURSE,engine=ENGINE,size=base["count"],source=base["source"],
         weights=base["body"],software=str(torch.__version__),proven=digest(root/"restart.json"),
         old=restart["setup"],limit=LIMIT,panels=list(PANELS),levels=list(LEVELS),lock=LOCK,salt=SALT,
         temp=old.TEMP,offset=4,code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
         draws={p+str(d):fingerprint(((roll(i,p,d),),)) for p in PANELS for d in (0,1)})


def control(s,level):
    assert level in LEVELS
    trace,delay,channel,charge=s[-2]
    assert trace.shape==(N,128) and charge.shape==(N,1)
    assert charge.eq(1.).all()
    value=trace.roll(-4,0) if level=="other" else trace
    z=charge*{"ordinary":1.,"higher":1.5,"other":1.,"quiet":0.}[level]
    return (*s[:-2],(value,delay,channel,z),s[-1])


def prefix(actor,p):
    prompt=[[0,1,*actor.tokens(s),3] for s in cases.instructions(p)]
    _,s=actor.advance(prompt)
    return s


def start(actor,state,k):
    s=control(state,k)
    out,after=actor.net(torch.full((N,1),2,dtype=torch.long),s)
    assert torch.equal(after[-2][3],s[-2][3])
    return out[:,0],after,torch.ones(N,dtype=torch.bool)


def verify_reference(actor,p,d,head,log,books,prior):
    assert old.key(head)==prior["replay"][d]["first"]
    for j,r in enumerate(old.decode(actor,log)):
        gold=books[d][j]["story"]
        assert r["ids"]==gold["ids"][:LIMIT]
        assert (r["reason"]=="end")==bool(len(gold["ids"])<LIMIT and gold["reason"]=="end")
        if r["reason"]=="end":
            assert r["text"]==gold["text"]


def batch(actor,mask,i,p,k,initial,staged,histories,phase):
    proof=fingerprint(initial)
    snap=start(actor,initial,k)
    start_hash=old.key(snap)
    out=[]
    responses=[]
    for d in (0,1):
        log,tail=old.segment(actor,mask,snap,roll(i,p,d))
        assert old.key(snap)==start_hash and fingerprint(initial)==proof
        if k=="ordinary" and p in PANELS[:2]:
            verify_reference(actor,p,d,snap,log,*histories)
        docs=old.decode(actor,log)
        records=[cases.grade(p,j,r) for j,r in enumerate(docs)]
        assert torch.isfinite(tail[0]).all()
        assert all(torch.isfinite(x).all() for z in tail[1] for x in z)
        responses.append(docs)
        out.append(dict(initial=start_hash,request=proof,final=old.key(tail),draw=d,
            count=len(log),marks=records,transcript=signature(docs)))
    stem=p+"_"+k
    f=staged/(stem+".private")
    if phase=="repeat":
        assert f.exists()
    file=keep(f,responses)
    return dict(file=file,panel=p,level=k,items=out)


def read_panel(p,panel,k,load=read):
    key=panel+"_"+k
    data=load(p/(key+".json"))
    assert data["panel"]==panel and data["level"]==k and data["setup"]==digest(p/"settings.json")
    path=p/(key+".private")
    assert data["file"]==digest(path)
    recorded=read(path)
    assert len(recorded)==2
    for d,z in enumerate(data["items"]):
        assert z["draw"]==d and len(recorded[d])==N
        assert z["transcript"]==signature(recorded[d])
        assert z["marks"]==[cases.grade(panel,j,y) for j,y in enumerate(recorded[d])]
    return data["items"]


def verify(p,r,load=read):
    panels={q:{k:read_panel(p,q,k,load) for k in LEVELS} for q in PANELS}
    for q,head in panels.items():
        assert len({item["request"] for v in head.values() for item in v})==1
        assert all(v[0]["initial"]==v[1]["initial"] for v in head.values())
    assert r==dict(setup=digest(p/"settings.json"),events=signature(panels),**cases.summarize(panels))
    return dict(source=digest(p/"result.json"),exact=len(PANELS)*len(LEVELS)*2*N)


def execute(h,a,i,phase,p,watch):
    root=baseline(h,a,i)
    info=setup(h,a,i)
    seal=keep(p/"settings.json",info)
    actor,mask,prior=old.load(h,a,i,COURSE,ENGINE,watch)
    assert prior==read(root/"settings.json")
    choices={}
    for q in PANELS:
        initial=prefix(actor,q)
        ref=(read(root/(q+".private")),read(root/(q+".json"))) if q in PANELS[:2] else ()
        choices[q]={}
        for k in LEVELS:
            key=p/(q+"_"+k+".json")
            if phase=="repeat" or not key.exists():
                if phase=="repeat":
                    assert key.exists()
                result=batch(actor,mask,i,q,k,initial,p,ref,phase)
                keep(key,dict(setup=seal,**result))
            choices[q][k]=read_panel(p,q,k)
            if phase=="smoke":
                return dict(calls=actor.net.calls,trial=digest(key))
        print(a,i,phase,q,[sum(m["success"] for x in choices[q][k] for m in x["marks"]) for k in LEVELS],
              flush=True)
    r=dict(setup=seal,events=signature(choices),**cases.summarize(choices))
    if phase=="repeat":
        assert read(p/"result.json")==r
    keep(p/"result.json",r)
    proof=verify(p,r)
    if phase=="repeat":
        keep(p/"restart.json",proof)
    print(a,i,phase,r["decision"])
    return dict(calls=actor.net.calls,trial=proof["source"])


@torch.no_grad()
def run(h,a,i,phase,attempt):
    assert sys.flags.isolated and not sys.flags.optimize and torch.cuda.is_available()
    assert a in old.PARENTS and i in (1,2,3) and phase in ("smoke","all","repeat") and attempt>0
    assert cases.lock()==LOCK
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    if phase=="repeat":
        assert (p/"result.json").exists()
    stage=p/(phase+str(attempt))
    stage.mkdir(exist_ok=False)
    begin=keep(stage/"begin.json",dict(seed=i,actor=a,phase=phase,attempt=attempt,design=LOCK,
         run=digest(Path(__file__)),course=digest(Path(cases.__file__))))
    watch=Monitor(stage,"test")
    try:
        watch(0,True)
        stats=execute(h,a,i,phase,p,watch)
        watch(stats["calls"]+1,True)
        keep(stage/"finished.json",dict(**stats,start=begin,seconds=time.monotonic()-watch.start,
                                        cooling=watch.seconds,readings=digest(stage/"samples.jsonl")))
    except Exception as ex:
        keep(stage/"stopped.json",dict(start=begin,seconds=time.monotonic()-watch.start,reason=type(ex).__name__))
        raise


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],int(sys.argv[5]))
