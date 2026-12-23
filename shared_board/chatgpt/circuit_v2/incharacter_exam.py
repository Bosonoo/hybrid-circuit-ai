"""INCHARACTER. One actor, direct owner messages. Only completed samples go to the examiner."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_fit as fit
import incharacter_cases as c
import incharacter_lesson as d
import incharacter_grade as judge
import twinclause_run as twin
import scriptorium_run as old
from book_reply import where
from twinclause_run import keep,read,digest,fingerprint,Monitor

FILES=tuple(sorted(set((*twin.FILES,*fit.FILES,"incharacter_exam","incharacter_grade","scriptorium_engine",
       "scriptorium_run","book_reply","midstream_run"))))
N=old.N
assert N*2==c.N and c.TEMP==old.TEMP
PHASES=("smoke","all","repeat")
GROUPS=tuple((f,s,d) for f in c.FORMS for s in range(4) for d in range(2))


def folder(h,a,i,v):
    return h/("v2incharacterread"+v+a+str(i))


def rolls(i):
    return torch.rand((c.BUDGET,c.N),generator=torch.Generator().manual_seed(c.SEED+3001*i),
                      dtype=torch.float64)


def config(h,a,i,v,src,get=read):
    assert v in c.ARMS and c.lock()==fit.CASES and d.frozen()==fit.LOCK
    parent=fit.old.fitted(h,a,i,"open")
    live=get(parent/"approved.json")
    assert src["sha256"]==live["flat"] and live["checkpoint"]==src["checkpoint"]
    trained={}
    if v!="frozen":
        p=fit.folder(h,a,i,v)
        cfg=get(p/"settings.json")
        for phase in fit.PHASES:
            r=fit.reading(p/phase,get)
            assert r["phase"]==phase and r["settings"]==digest(p/"settings.json")
            trained[phase]=digest(p/phase/"result.json")
        assert get(p/"pre"/"proof.json")==get(p/"fit"/"proof.json")
        assert cfg==fit.method(a,i,v,src,cfg["data"])
        trained.update(adapted=r["trained"],settings=digest(p/"settings.json"),fixed=r["frozen"])
    return dict(actor=a,seed=i,course=v,benchmark=fit.CASES,lock=fit.LOCK,parent=src,training=trained,
              code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
              draw=fingerprint(((rolls(i),),)),temperature=c.TEMP,budget=c.BUDGET,short=c.BRIEF,batch=N,
              engine=twin.ENGINE,software=str(torch.__version__))


def actor(h,a,i,v,watch):
    r,port,src=fit.old.inherited(h,a,i,"open")
    cfg=config(h,a,i,v,src)
    if v!="frozen":
        x=cfg["training"]
        assert fit.immutable(r.net)==x["fixed"]
        target=fit.selected(r.net)
        fit.saved(fit.folder(h,a,i,v),"fit",x["settings"],target)
        assert fit.checksum(target)==x["adapted"] and fit.immutable(r.net)==x["fixed"]
    old.old.setup("cuda",i)
    r.net=old.Transition(r.net,twin.ENGINE,watch)
    return r,port.mask,cfg


def greedy(r,mask,snap):
    scores,state,alive=snap
    calls=[]
    for _ in range(c.BRIEF):
        if not alive.any():
            break
        ids=scores.masked_fill(~mask,-torch.inf).argmax(-1)
        assert mask[ids].all()
        bad=(~mask[scores.argmax(-1)])&alive
        calls.append(torch.stack((torch.where(alive,ids,-1),bad.long()),1))
        output,nxt=r.net(ids[:,None],state)
        scores=output[:,0]
        state=where(alive,nxt,state)
        alive=alive & ids.ne(3)
    return torch.stack(calls),(scores,state,alive)


def answer(r,mask,token_lists,state=None,noise=None):
    start=(*r.advance(token_lists,state),torch.ones(N,dtype=torch.bool))
    before=old.key(start)
    log,end=(greedy(r,mask,start) if noise is None else old.segment(r,mask,start,noise))
    assert before==old.key(start)
    return old.decode(r,log),end[1],old.witness(start,log,end)


def prompt(r,msg,fresh=False):
    return [[*([0] if fresh else []),1,*r.tokens(q),3,2] for q in msg]


def panel(r,mask,noise,f,idx,g):
    cases=[c.trial(f,j,*c.DIRECTIONS[idx]) for j in range(g*N,(g+1)*N)]
    begin=[r.tokens(t["setup"]) for t in cases]
    _,account=r.advance([[0,1,*z] for z in begin])
    context=fingerprint(account)
    seals={}
    answers=[{} for _ in cases]
    def call(name,pieces,s=None,draws=None):
        words,tail,record=answer(r,mask,pieces,s,draws)
        assert name not in seals
        seals[name]=record
        for msg,out in zip(words,answers,strict=True):
            out[name]=msg
        return tail
    for k,name in enumerate(c.BRANCHES):
        suffix=[]
        for u,a in zip(cases,begin,strict=True):
            full=r.tokens(u["setup"]+" "+u["ask"][k])
            assert full[:len(a)]==a and full[len(a):] and min(full)>=8
            suffix.append([*full[len(a):],3,2])
        out=call(name,suffix,account,noise[:,g*N:(g+1)*N] if not k else None)
        assert context==fingerprint(account)
        if not k:
            ending=out
            last=fingerprint(ending)
    q=[c.ASK_NAME[c.FORMS.index(f)]]*N
    ask=prompt(r,q)
    call("instant",ask,ending)
    aside=call("interruption",prompt(r,[c.DISTRACT]*N),ending)
    call("delayed",ask,aside)
    call("reset",prompt(r,q,True))
    assert last==fingerprint(ending)
    return dict(context=context,ending=last,proof=seals),answers


def rehearse(r,mask,g):
    # Independent retained tasks with the same turn codes, no teacher output.
    samples=d.controls()[g*N:(g+1)*N]
    answers=[[] for _ in samples]
    seals=[]
    for k in range(4):
        choices,_,seal=answer(r,mask,prompt(r,[z[k][0] for z in samples],True))
        seals.append(seal)
        for a,b in zip(answers,choices,strict=True):
            a.append(b)
    return dict(proof=seals),answers


TEST=GROUPS+(("retention",0,0),("retention",0,1))


def stem(part):
    return "%s_%d_%d"%part


def score(corpus,part,batch):
    f,k,g=part
    assert len(batch)==N
    if f=="retention":
        return [r for j,data in enumerate(batch,g*N) for r in judge.practice_checks(data,j)]
    return [judge.mark(corpus,f,j,k,z) for j,z in enumerate(batch,g*N)]


def check(p,seal,part,corpus,get=read):
    path=p/(stem(part)+".json")
    blob=path.with_suffix(".private")
    cfg=get(path)
    assert cfg["header"]==seal and cfg["part"]==list(part)
    assert digest(blob)==cfg["bank"]
    data=read(blob)
    rows=score(corpus,part,data)
    assert c.signature(rows)==cfg["score"]
    if part in GROUPS:
        assert set(cfg["proof"])==set(c.BRANCHES)|{"instant","delayed","reset","interruption"}
        assert all(r["active"]==N and r["ticks"]>=1 for r in cfg["proof"].values())
    else:
        assert len(cfg["proof"])==4
    return rows


def audit(p,cfg,get=read):
    seal=digest(p/"settings.json")
    corpus=judge.corpus(cfg["seed"])
    files={}
    main=[]
    control=[]
    for part in TEST:
        path=p/(stem(part)+".json")
        if not path.exists():
            continue
        raw=check(p,seal,part,corpus,get)
        files[path.name]=digest(path)
        (main if part in GROUPS else control).extend(raw)
    result=None
    if len(files)==len(TEST):
        result=dict(setup=seal,source=files,parity=digest(p/"parity.json"),
                    stories=c.signature(main),retention=c.signature(control),summary=judge.summary(main,control))
    return main,control,result


def proof(p):
    return dict(result=digest(p/"result.json"),worlds=c.N*4*2,old=c.N*4,visits=len(TEST))


def examine(h,a,i,v,p,phase,watch):
    r,mask,cfg=actor(h,a,i,v,watch)
    repeat=phase=="repeat"
    seal=keep(p/"settings.json",cfg)
    assert cfg["training"] or v=="frozen"
    keep(p/"parity.json",dict(setup=seal,**r.net.test))
    sample=rolls(i)
    corpus=judge.corpus(i)
    for part in TEST[::-1] if repeat else TEST:
        path=p/(stem(part)+".json")
        out=path.with_suffix(".private")
        if repeat:
            assert path.exists() and out.exists()
        if not path.exists() or repeat:
            meta,raw=panel(r,mask,sample,*part) if part in GROUPS else rehearse(r,mask,part[2])
            marks=score(corpus,part,raw)
            keep(path,dict(header=seal,part=list(part),bank=keep(out,raw),score=c.signature(marks),**meta))
        check(p,seal,part,corpus)
        if phase=="smoke":
            return dict(calls=r.net.calls,trial=digest(path))
        if part[2]==1:
            print(a,i,v,phase,stem(part),r.net.calls,flush=True)
    main,control,result=audit(p,cfg)
    assert result
    if repeat:
        assert read(p/"result.json")==result
    keep(p/"result.json",result)
    if repeat:
        keep(p/"restart.json",proof(p))
    print(a,i,v,phase,[(x["form"],x["all_success"],x["all_complete"]) for x in result["summary"]],flush=True)
    return dict(calls=r.net.calls,trial=digest(p/"result.json"))


@torch.no_grad()
def run(h,a,i,v,phase,attempt):
    assert sys.flags.isolated and not sys.flags.optimize and torch.cuda.is_available()
    assert phase in PHASES and v in c.ARMS and a in fit.PARENTS
    assert attempt>0 and i in (1,2,3)
    p=folder(h,a,i,v)
    if phase=="repeat":
        assert (p/"result.json").exists()
    slot=p/(phase+str(attempt))
    slot.mkdir(exist_ok=False,parents=True)
    begin=keep(slot/"begin.json",dict(phase=phase,actor=a,seed=i,course=v,attempt=attempt,
                held=fit.CASES,source=digest(Path(__file__))))
    watch=Monitor(slot,"test")
    try:
        watch(0,True)
        data=examine(h,a,i,v,p,phase,watch)
        watch(data["calls"]+1,True)
        keep(slot/"finished.json",dict(begin=begin,**data,seconds=time.monotonic()-watch.start,
             cooling=watch.seconds,checks=watch.n,samples=digest(slot/"samples.jsonl")))
    except BaseException as exc:
        keep(slot/"stop.json",dict(begin=begin,kind=type(exc).__name__,step=watch.step,checks=watch.n))
        raise


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5],int(sys.argv[6]))
