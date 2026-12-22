"""TWINCLAUSE. Fork the electrical account and cross paired histories only in the examiner."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import sys
from collections import Counter
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinclause_cases as cases
import intentline_run as previous
import intentliner_run as ancestor
from intentline_run import old,keep,digest,read,signature,Monitor,fingerprint,baseline,COURSE,ENGINE
from twinclause_cases import N,SALT,LEVELS,PANELS,LIMIT,title

LOCK="8d725a4d0cdeff67828b4606584054d21fb819981dbfbffc4138912e05a3963b"
FILES=(*ancestor.FILES,"twinclause_cases","twinclause_run")


def folder(h,a,i):
    return h/("v2twinclause"+a+str(i))


def noise(i,d):
    gen=torch.Generator().manual_seed(SALT+307*i+13691*d)
    return torch.rand((LIMIT,N),dtype=torch.float64,generator=gen)


def setup(h,a,i,take=read):
    earlier=previous.setup(h,a,i,take)
    return dict(earlier,levels=list(cases.arms(a)),panels=list(map(title,PANELS)),
          offset=cases.SHIFT,lock=LOCK,salt=SALT,short=cases.budget("job"),
          code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
          draws={str(d):fingerprint(((noise(i,d),),)) for d in (0,1)})


def encode(tokens,u):
    plans={}
    for r in (0,1):
        bases=[tokens(cases.passage(u,j,r)) for j in range(N)]
        plans[r,"context"]=[[0,1,*b] for b in bases]
        for k in cases.REQUESTS:
            suffix=[]
            for j,b in enumerate(bases):
                words=tokens(cases.message((u,k,r),j))
                assert b==words[:len(b)] and len(b)<len(words) and min(words)>=8
                suffix.append([*words[len(b):],3])
            plans[r,k]=suffix
    for k in cases.REQUESTS:
        for j in range(N):
            a,b=[plans[r,"context"][j]+plans[r,k][j] for r in (0,1)]
            assert a!=b and Counter(a)==Counter(b) and plans[0,k][j]==plans[1,k][j]
    return plans


def cross(s,other,k,a):
    assert k in cases.arms(a) and len(s)==len(other)
    size=len(s)-(4 if a=="onceballadlarge" else 2)
    assert size>0 and s[-2][0].shape==(N,128)
    if a=="onceballadlarge":
        assert [v.shape[1] for v in s[-4]]==[6144,1] and [v.shape[1] for v in s[-3]]==[6144,32]
    all_=set(range(len(s)))
    moved={"core":set(range(size)),"full":all_,"ordinary":set(),
         "rivet":{size},"rolling":{size+1},"except_rivet":all_-{size}}[k]
    return tuple(tuple(v.clone() for v in (other[j] if j in moved else group)) for j,group in enumerate(s))


def batch(actor,mask,a,i,panel,k,states,original,plans,path,phase):
    _,kind,r=panel
    own,other=states[r],states[1-r]
    before,opposite=map(fingerprint,(own,other))
    changed=cross(own,other,k,a)
    snap=ancestor.begin(actor,changed)
    request=signature([plans[r,"context"][j]+plans[r,kind][j] for j in range(N)])
    head=old.key(snap)
    answers=[]
    data=[]
    for d in (0,1):
        log,last=old.segment(actor,mask,snap,noise(i,d)[:cases.budget(kind)])
        assert old.key(snap)==head and fingerprint(own)==before and fingerprint(other)==opposite
        assert torch.isfinite(last[0]).all() and all(torch.isfinite(x).all() for g in last[1] for x in g)
        rows=old.decode(actor,log)
        answers.append(rows)
        data.append(dict(initial=head,request=before,donor=opposite,changed=fingerprint(changed),
            draw=d,count=len(log),input=request,account=original[r],final=old.key(last),
            marks=[cases.grade(panel,j,v) for j,v in enumerate(rows)],transcript=signature(rows)))
    private=path/(title(panel)+"_"+k+".private")
    if phase=="repeat":
        assert private.exists()
    return dict(panel=title(panel),level=k,items=data,file=keep(private,answers))


def read_panel(p,panel,k,take=read):
    name=title(panel)+"_"+k
    info=take(p/(name+".json"))
    assert info["level"]==k and info["panel"]==title(panel) and info["setup"]==digest(p/"settings.json")
    src=p/(name+".private")
    assert info["file"]==digest(src)
    answers=read(src)
    assert len(answers)==len(info["items"])==2
    for d,x in enumerate(info["items"]):
        assert x["draw"]==d and x["transcript"]==signature(answers[d]) and len(answers[d])==N
        assert x["marks"]==[cases.grade(panel,j,v) for j,v in enumerate(answers[d])]
        assert x["count"]<=cases.budget(panel[1])
    return info["items"]


def result(p,a,events):
    outcomes,transfers=cases.summarize(events,a)
    obj=dict(setup=digest(p/"settings.json"),events=signature(events),**outcomes)
    return obj,transfers


def proof(p,a):
    return dict(source=digest(p/"result.json"),exact=len(PANELS)*len(cases.arms(a))*2*N)


def execute(h,a,i,phase,p,watch):
    cfg=setup(h,a,i)
    seal=keep(p/"settings.json",cfg)
    actor,mask,prior=old.load(h,a,i,COURSE,ENGINE,watch)
    assert prior==read(baseline(h,a,i)/"settings.json")
    events={}
    for u in cases.FORMS:
        plans=encode(actor.tokens,u)
        context=[actor.advance(plans[r,"context"])[1] for r in (0,1)]
        originals=[fingerprint(z) for z in context]
        assert originals[0]!=originals[1]
        for task in cases.REQUESTS:
            states=[actor.advance(plans[r,task],context[r])[1] for r in (0,1)]
            assert originals==[fingerprint(z) for z in context]
            for r in (0,1):
                panel=(u,task,r)
                name=title(panel)
                events[name]={}
                for k in cases.arms(a):
                    key=p/(name+"_"+k+".json")
                    if phase=="repeat" or not key.exists():
                        if phase=="repeat":
                            assert key.exists()
                        measurement=batch(actor,mask,a,i,panel,k,states,originals,plans,p,phase)
                        keep(key,dict(setup=seal,**measurement))
                    events[name][k]=read_panel(p,panel,k)
                    if phase=="smoke":
                        return dict(calls=actor.net.calls,trial=digest(key))
            print(a,i,phase,u,task,actor.net.calls,flush=True)
    receipt,_=result(p,a,events)
    if phase=="repeat":
        assert read(p/"result.json")==receipt
    keep(p/"result.json",receipt)
    stats=proof(p,a)
    if phase=="repeat":
        keep(p/"restart.json",stats)
    print(a,i,phase,receipt["decision"])
    return dict(calls=actor.net.calls,trial=stats["source"])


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
