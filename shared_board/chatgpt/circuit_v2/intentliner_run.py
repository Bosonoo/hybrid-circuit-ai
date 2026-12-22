"""INTENTLINER. Exchange internal requests in a frozen writer."""
from pathlib import Path
import sys
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import json
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intentline_run as previous
import intentliner_cases as cases
import scriptorium_run as old
from scriptorium_run import digest,read,signature,Monitor,fingerprint
from intentliner_cases import PANELS,LEVELS,SALT,N,LIMIT

LOCK="4bef09cca65bf999c7a5130736fa4efb2c3763b86dca34d41f7a7b3db26823b3"
FILES=(*previous.FILES,"intentliner_cases","intentliner_run","book_cell","book_rivet",
       "book_glint","refrain_cell","book_duet")
COURSE="early"
ENGINE="graph"


def folder(h,a,i):
    return h/("v2intentliner"+a+str(i))


def baseline(h,a,i):
    return old.folder(h,a,i,COURSE,ENGINE)


def keep(p,r):
    if not p.exists():
        with p.open("xb") as f:
            f.write(json.dumps(r,sort_keys=True,allow_nan=False).encode())
    assert read(p)==r
    return digest(p)


def roll(i,p,d):
    if p!="reversed":
        return previous.roll(i,p,d)
    g=torch.Generator().manual_seed(SALT+307*i+13691*d)
    return torch.rand((LIMIT,N),dtype=torch.float64,generator=g)


def setup(h,a,i,take=read):
    origin=previous.folder(h,a,i)
    before=take(origin/"settings.json")
    assert before==dict(previous.setup(h,a,i,take),software=before["software"])
    proof=previous.verify(origin,take(origin/"result.json"),take)
    assert proof==take(origin/"restart.json")
    return dict(before,levels=list(cases.levels(a)),panels=list(PANELS),lock=LOCK,salt=SALT,
             previous=digest(origin/"restart.json"),software=str(torch.__version__),
             code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
             draws={p+str(d):fingerprint(((roll(i,p,d),),)) for p in PANELS for d in (0,1)})


def exchange(s,k,a):
    assert k in cases.levels(a)
    large=a=="onceballadlarge"
    core=len(s)-(4 if large else 2)
    assert core>0 and s[-2][0].shape==(N,128)
    if large:
        assert [v.shape[1] for v in s[-4]]==[6144,1]
        assert [v.shape[1] for v in s[-3]]==[6144,32]
    assert all(x.shape[0]==N for group in s for x in group)
    subsets={"ordinary":set(),"full":set(range(len(s))),"core":set(range(core))}
    if large:
        for name,swap in zip(("rivet","rolling","banks"),({core},{core+1},{core,core+1}),strict=True):
            subsets[name]=swap
            subsets["except_"+name]=subsets["full"]-swap
    # No shared storage, even for the sham. Each row has one source and
    # every receiving group gets its own matched donor, offset by four.
    def move(j,m,x):
        change=((j==len(s)-2 and m==0) if k=="request" else j in subsets[k])
        return x.roll(-4,0) if change else x.clone()
    return tuple(tuple(move(j,m,v) for m,v in enumerate(group)) for j,group in enumerate(s))


def begin(actor,s):
    logits,after=actor.net(torch.full((N,1),2,dtype=torch.long),s)
    return logits[:,0],after,torch.ones(N,dtype=torch.bool)


def prefix(actor,p):
    _,s=actor.advance([[0,1,*actor.tokens(q),3] for q in cases.instructions(p)])
    return s


def batch(actor,mask,a,i,q,level,initial,staged,previous_root,phase):
    anchor=fingerprint(initial)
    swapped=exchange(initial,level,a)
    changed=fingerprint(swapped)
    snap=begin(actor,swapped)
    start=old.key(snap)
    if level=="ordinary":
        assert anchor==changed
    if level=="request":
        assert fingerprint(previous.control(initial,"other"))==changed
    base=begin(actor,initial) if level=="full" else None
    if base is not None:
        assert torch.equal(snap[0],base[0].roll(-4,0))
    responses=[]
    items=[]
    for d in (0,1):
        noise=roll(i,q,d)
        log,tail=old.segment(actor,mask,snap,noise)
        if base is not None:
            # Permuting sample rows in the opposite direction recovers
            # the full exchange, even when some members finish early.
            other,_=old.segment(actor,mask,base,noise.roll(4,1))
            assert torch.equal(log,other.roll(-4,1))
        docs=old.decode(actor,log)
        assert old.key(snap)==start and fingerprint(initial)==anchor and fingerprint(swapped)==changed
        assert torch.isfinite(tail[0]).all() and all(torch.isfinite(x).all() for g in tail[1] for x in g)
        if q!="reversed" and level in ("ordinary","request"):
            last=q+("_ordinary" if level=="ordinary" else "_other")
            saved=read(previous_root/(last+".json"))["items"][d]
            assert saved["initial"]==start and saved["final"]==old.key(tail)
            assert docs==read(previous_root/(last+".private"))[d]
        items.append(dict(draw=d,count=len(log),request=anchor,changed=changed,initial=start,
                  final=old.key(tail),transcript=signature(docs),
                  individual=[signature(row) for row in docs],
                  marks=[cases.grade(q,j,row) for j,row in enumerate(docs)]))
        responses.append(docs)
    path=staged/(q+"_"+level+".private")
    if phase=="repeat":
        assert path.exists()
    return dict(file=keep(path,responses),panel=q,level=level,items=items)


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
        assert z["transcript"]==signature(recorded[d]) and z["individual"]==[signature(x) for x in recorded[d]]
        assert z["marks"]==[cases.grade(panel,j,y) for j,y in enumerate(recorded[d])]
    return data["items"]


def verify(p,r,load=read):
    a=load(p/"settings.json")["actor"]
    arms=cases.levels(a)
    panels={q:{k:read_panel(p,q,k,load) for k in arms} for q in PANELS}
    for q,head in panels.items():
        assert len({item["request"] for v in head.values() for item in v})==1
        assert all(v[0]["initial"]==v[1]["initial"] for v in head.values())
    assert r==dict(setup=digest(p/"settings.json"),events=signature(panels),**cases.summarize(panels,a))
    return dict(source=digest(p/"result.json"),exact=len(PANELS)*len(arms)*2*N)


def execute(h,a,i,phase,p,watch):
    root=baseline(h,a,i)
    info=setup(h,a,i)
    seal=keep(p/"settings.json",info)
    actor,mask,prior=old.load(h,a,i,COURSE,ENGINE,watch)
    assert prior==read(root/"settings.json")
    choices={}
    for q in PANELS:
        initial=prefix(actor,q)
        ref=previous.folder(h,a,i)
        choices[q]={}
        for k in cases.levels(a):
            key=p/(q+"_"+k+".json")
            if phase=="repeat" or not key.exists():
                if phase=="repeat":
                    assert key.exists()
                result=batch(actor,mask,a,i,q,k,initial,p,ref,phase)
                keep(key,dict(setup=seal,**result))
            choices[q][k]=read_panel(p,q,k)
            if phase=="smoke":
                return dict(calls=actor.net.calls,trial=digest(key))
        print(a,i,phase,q,[sum(m["success"] for x in choices[q][k] for m in x["marks"]) for k in cases.levels(a)],
              flush=True)
    r=dict(setup=seal,events=signature(choices),**cases.summarize(choices,a))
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
