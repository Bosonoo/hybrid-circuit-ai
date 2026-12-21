"""SCRIPTORIUMR. Direct writing with independent rollouts and examiner-only state interventions."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import credit_play as old
import scriptorium_play as control
import midstream_run as m
from midstream_run import (DRAWS,N,STEP,NEXT,LIMIT,TEMP,ask,reads,signature,private,digest,store,read,
    checkpoint,decode,segment,key,witness,fingerprint)
from credit_cases import (SEED,COURSES,PARENTS,PANEL,lock,questions,prompts,cases,audit,named,
                               carry,transfer)
from scriptorium_engine import Transition,ENGINES
from scriptorium_cell import intervene
from hinge_home import Monitor

CONDITIONS=("reference",*COURSES)
PARTS=(*PANEL,"sham","erase","swap")
FILES=("credit_run","credit_play","credit_cases","scriptorium_run","scriptorium_play","scriptorium_engine","scriptorium_cell",
       "scriptorium_cases","midstream_cases","midstream_run","autograph_play","autograph_cases",
       "selfname_cases","book_reply","book_scan","refrain_run","hinge_home")


def panel(part):
    return part if part in PANEL else "return"


def scope(k):
    return ("remix",) if k=="reference" else PARTS


def phases(k,mode):
    if mode=="main":
        return ("remix",) if k=="reference" else PANEL
    if mode=="exchange":
        assert k!="reference"
        return PARTS[len(PANEL):]
    assert mode=="restart"
    return scope(k)


def folder(h,a,i,k,engine):
    return h/("v2creditroll"+engine+k+a+str(i))


def rolls(i,p,d):
    if not transfer(p):
        return m.randoms(i,p,d)
    seed=SEED+i*1973+PANEL.index(p)*69
    s=torch.rand((LIMIT,N),dtype=torch.float64,generator=torch.Generator().manual_seed(seed))
    if d and not carry(p):
        s[:64]=torch.rand((64,N),dtype=s.dtype,generator=torch.Generator().manual_seed(seed+50000))
    return s


def starts(i,p,d):
    assert carry(p)
    if p=="carry":
        return reads(i,"begin",d)
    return torch.rand((64,N),dtype=torch.float64,
               generator=torch.Generator().manual_seed(SEED+i*1973+17513*(d+1)+(942011 if p=="remix" else 0)))


def method(a,i,k,info,engine):
    out=dict(actor=a,seed=i,course=k,engine=engine,software=str(torch.__version__),
        source=info["checkpoint"],body=info["sha256"],count=info["count"],alphabet=info["alphabet"],
        hold=lock(),cuts=[STEP,NEXT],temp=TEMP,limit=LIMIT,parts=list(scope(k)),
        code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})
    signals=[v for p in PANEL for d in DRAWS for v in ([rolls(i,p,d)]+([starts(i,p,d)] if carry(p) else []))]
    return dict(**out,draws=sha256(b"".join(x.numpy().tobytes() for x in signals)).hexdigest())


def load(h,a,i,k,engine,watch):
    if k=="reference":
        r,port,info=control.inherited(h,a,i,"early")
    else:
        r,port,info=old.inherited(h,a,i,k)
    cfg=method(a,i,k,info,engine)
    old.setup("cpu" if engine=="cpu" else "cuda",i)
    r.net=Transition(r.net,engine,watch)
    cfg["parity"]=r.net.test
    return r,port.mask,cfg


def prefix(reader,mask,i,p):
    if not carry(p):
        return [(None,None)]*2
    return [ask(reader,mask,[u["request"] for u in cases(p)],starts(i,p,d),64,None,False) for d in DRAWS]


def readout(reader,mask,p,samples,state):
    before=fingerprint(state)
    q={k:ask(reader,mask,[s]*N,samples,12,state)[0] for k,s in questions(p).items()}
    assert fingerprint(state)==before
    return q


def draw(reader,mask,i,part,d,root,first):
    p=panel(part)
    opening,s=first[d]
    signal=rolls(i,p,d)
    if part not in PANEL:
        s=intervene(s,part,first[1-d][1])
    pre=fingerprint(s) if s is not None else "empty"
    ready=reader.advance([([0] if s is None else [])+[1,*reader.tokens(t),3,2] for t in prompts(p)],s)
    init=(*ready,torch.ones(N,dtype=torch.bool))
    head,x=segment(reader,mask,init,signal[:STEP])
    # Replay the entire beginning, from the very same numerical pressures.
    check,copy=m.old.decode_batch(reader,ready,mask,signal,STEP,False)
    assert check==decode(reader,head) and fingerprint(copy)==fingerprint(x[1])
    path=m.saved(root,part,d)
    checkpoint(path,x)
    next_,y=segment(reader,mask,x,signal[STEP:STEP+NEXT])
    verify=witness(x,next_,y)
    tail,z=segment(reader,mask,y,signal[STEP+NEXT:])
    choices=decode(reader,torch.cat((head,next_,tail),0))
    responses=readout(reader,mask,p,signal,z[1])
    result=[]
    for j,r in enumerate(choices):
        book=dict(story=r,**{k:v[j] for k,v in responses.items()})
        if opening is not None:
            book["opening"]=opening[j]
        assert (r["reason"]=="limit")==bool(z[-1][j])
        result.append(book)
    return result,dict(snapshot=digest(path),witness=verify,state=key(z),draw=d,
                     prefix=pre,first=key(init),steps=len(tail)+len(head)+len(next_))


def verify(p,part,take=read):
    r=take(p/(part+".json"))
    path=p/(part+".private")
    assert r["settings"]==digest(p/"settings.json") and r["proof"]==digest(path) and r["part"]==part
    docs=read(path)
    rows,s=audit(panel(part),docs)
    assert r["score"]==s and r["items"]==signature(rows)
    for d,a in enumerate(r["replay"]):
        assert a["draw"]==d and a["snapshot"]==digest(m.saved(p,part,d))
    if part not in PANEL:
        natural,_,oldrec=verify(p,"return",take)
        assert [[b["opening"] for b in g] for g in natural]==[[b["opening"] for b in g] for g in docs]
        if part=="sham":
            assert docs==natural
            for x,y in zip(oldrec["replay"],r["replay"],strict=True):
                assert all(x[k]==y[k] for k in x if k!="snapshot")
    return docs,rows,r


def collect(r,mask,i,p,part):
    dest=p/(part+".json")
    if not dest.exists():
        start=time.monotonic()
        entry=r.net.calls
        first=prefix(r,mask,i,panel(part))
        data=[]
        traces=[]
        for d in DRAWS:
            items,record=draw(r,mask,i,part,d,p,first)
            data.append(items)
            traces.append(record)
            print(part,d,record["steps"],flush=True)
        raw=p/(part+".private")
        private(raw,data)
        rows,s=audit(panel(part),data)
        store(dest,dict(part=part,settings=digest(p/"settings.json"),proof=digest(raw),
            score=s,items=signature(rows),replay=traces,calls=r.net.calls-entry,seconds=time.monotonic()-start))
    return verify(p,part)[-1]


def proof(p,k,take=read):
    return dict(setup=digest(p/"settings.json"),
       parts={q:m.receipt(p/(q+".json"),verify(p,q,take)[-1]) for q in scope(k)})


def resume(r,mask,i,k,p):
    record=proof(p,k)
    for part in scope(k):
        _,_,doc=verify(p,part)
        checks=[]
        for item in doc["replay"]:
            d=item["draw"]
            x=torch.load(m.saved(p,part,d),map_location="cpu",weights_only=True)
            mid,y=segment(r,mask,x,rolls(i,panel(part),d)[STEP:STEP+NEXT])
            seen=witness(x,mid,y)
            assert seen==item["witness"]
            checks.append(signature(seen))
        assert record["parts"][part]["matches"]==checks
    path=p/"restart.json"
    if not path.exists():
        store(path,record)
    assert read(path)==record
    print("Verified",len(record["parts"])*2,"saved continuations",flush=True)


@torch.inference_mode()
def run(h,a,i,k,mode,engine="graph",attempt=1):
    assert sys.flags.isolated and not sys.flags.optimize
    p=folder(h,a,i,k,engine)
    p.mkdir(exist_ok=True)
    stage=p/(mode+str(attempt))
    stage.mkdir(exist_ok=False)
    active=engine!="cpu"
    watch=Monitor(stage,"test") if active else (lambda *args:None)
    start=time.monotonic()
    parts=phases(k,mode)
    store(stage/"begin.json",dict(arm=a,seed=i,course=k,phase=mode,engine=engine,
          attempt=attempt,entry=digest(Path(__file__)),parts=list(parts)))
    try:
        watch(0,True)
        r,mask,cfg=load(h,a,i,k,engine,watch)
        path=p/"settings.json"
        if not path.exists():
            assert mode=="main"
            store(path,cfg)
        assert cfg==read(path)
        print(a,i,k,mode,cfg["parity"],flush=True)
        if mode=="restart":
            resume(r,mask,i,k,p)
        else:
            for part in parts:
                outcome=collect(r,mask,i,p,part)
                print(part,outcome["score"],flush=True)
        watch(r.net.calls+1,True)
        store(stage/"finished.json",dict(seconds=time.monotonic()-start,ticks=r.net.calls,
                setup=digest(path),files={n:digest(p/(n+".json")) for n in parts},
                begin=digest(stage/"begin.json"),samples=digest(stage/"samples.jsonl") if active else "cpu"))
    except BaseException as exc:
        if not (stage/"finished.json").exists():
            store(stage/"stopped.json",dict(seconds=time.monotonic()-start,reason=type(exc).__name__))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=CONDITIONS)
    cli.add_argument("mode",choices=("main","exchange","restart"))
    cli.add_argument("--engine",choices=ENGINES,default="graph")
    cli.add_argument("--attempt",type=int,default=1)
    run(**vars(cli.parse_args()))
