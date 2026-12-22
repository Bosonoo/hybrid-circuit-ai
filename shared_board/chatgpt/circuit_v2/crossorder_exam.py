"""CROSSORDER. Free generation on four reference and two held accounts, plus long retention."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import time
from pathlib import Path
from collections import Counter
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossorder_fit as fit
import crossorder_cases as cases
import twinclause_run as twin
import scriptorium_run as old
from crossorder_cases import signature,N,title,FORMS,PANELS,REQUESTS
from twinclause_run import keep,read,digest,fingerprint,Monitor

FILES=tuple(sorted(set((*twin.FILES,*fit.FILES,"crossorder_exam","scriptorium_engine"))))
LONG="single"
PHASES=("smoke","all","repeat")
SALT=cases.SEED+7000


def folder(h,a,i,v):
    return h/("v2crossorderread"+v+a+str(i))


def proof(p):
    return dict(source=digest(p/"result.json"),count=2*N*len(PANELS),long_count=2*N)


def draws(i,d,u):
    if u in cases.twin.FORMS:
        return twin.noise(i,d)
    g=torch.Generator().manual_seed(SALT+589*i+14141*d)
    return torch.rand((cases.twin.LIMIT,N),generator=g,dtype=torch.float64)


def encode(tokens,u):
    info={}
    for r in (0,1):
        accounts=[tokens(cases.passage(u,j,r)) for j in range(N)]
        info[r,"context"]=[[0,1,*x] for x in accounts]
        for k in REQUESTS:
            prompts=[tokens(cases.message((u,k,r),j)) for j in range(N)]
            tails=[]
            for p,a in zip(prompts,accounts,strict=True):
                assert p[:len(a)]==a and min(p)>=8 and len(p)>len(a)
                tails.append([*p[len(a):],3])
            info[r,k]=tails
    for j in range(N):
        a,b=[info[r,"context"][j] for r in (0,1)]
        assert Counter(a)==Counter(b) and a!=b
        for k in REQUESTS:
            assert info[0,k][j]==info[1,k][j]
    if u in cases.twin.FORMS:
        assert info==twin.encode(tokens,u)
    return info


def setup(h,a,i,v,get=read):
    assert cases.lock()==fit.CASES and v in cases.LEVELS
    base=twin.baseline(h,a,i)
    reference=get(base/"settings.json")
    seal=get(base/"restart.json")
    assert seal["setup"]==digest(base/"settings.json")
    old_doc=get(base/(LONG+".json"))
    assert seal["parts"][LONG]==old.m.receipt(base/(LONG+".json"),old_doc)
    trained={}
    if v!="frozen":
        p=fit.folder(h,a,i,v)
        cfg=get(p/"settings.json")
        for phase in fit.PHASES:
            r=fit.reading(p/phase,get)
            assert r["phase"]==phase and r["settings"]==digest(p/"settings.json")
            trained[phase]=digest(p/phase/"result.json")
        assert get(p/"pre"/"proof.json")==get(p/"fit"/"proof.json")
        assert cfg==fit.method(a,i,v,cfg["parent"],cfg["data"])
        assert reference["body"]==cfg["parent"]["sha256"] and reference["source"]==cfg["parent"]["checkpoint"]
        trained.update(adapted=r["trained"],settings=digest(p/"settings.json"),fixed=r["frozen"])
    return dict(actor=a,seed=i,course=v,trainer=trained,parent=digest(base/"settings.json"),
          origin=reference["body"],question=fit.CASES,permission=reference["alphabet"],
          temperature=old.TEMP,reference=digest(base/"restart.json"),step=fit.STEPS,
          short=cases.twin.budget("job"),initial=cases.twin.LIMIT,full=old.LIMIT,engine=twin.ENGINE,
          torch=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
          samples=fingerprint((tuple(draws(i,d,u) for u in FORMS for d in old.DRAWS),)))


def actor(h,a,i,v,cfg,watch):
    r,port,src=fit.old.inherited(h,a,i,"early")
    assert src["sha256"]==cfg["origin"] and src["alphabet"]==cfg["permission"]
    if v!="frozen":
        x=cfg["trainer"]
        assert fit.immutable(r.net)==x["fixed"]
        fit.saved(fit.folder(h,a,i,v),"fit",x["settings"],r.net.goal)
        assert fit.checksum(r.net.goal)==x["adapted"]
    old.old.setup("cuda",i)
    r.net=old.Transition(r.net,twin.ENGINE,watch)
    if v=="frozen":
        assert r.net.test==read(twin.baseline(h,a,i)/"settings.json")["parity"]
    return r,port.mask


def test_single(reader,mask,i):
    prompts=[[0,1,*reader.tokens(s),3,2] for s in old.prompts(LONG)]
    start=reader.advance(prompts)
    snap=(*start,torch.ones(N,dtype=torch.bool))
    reference=old.key(snap)
    stories=[]
    ends=[]
    for d in old.DRAWS:
        sample=old.rolls(i,LONG,d)
        tape,last=old.segment(reader,mask,snap,sample)
        assert old.key(snap)==reference
        text=old.decode(reader,tape)
        questions=old.readout(reader,mask,LONG,sample,last[1])
        books=[dict(story=r,**{k:v[j] for k,v in questions.items()}) for j,r in enumerate(text)]
        stories.append(books)
        ends.append(old.key(last))
    return stories,dict(start=reference,ends=ends)


def panel_key(p,panel):
    return p/(title(panel)+".json")


def check_panel(p,panel,get=read):
    dest=panel_key(p,panel)
    code=get(dest)
    assert code["setup"]==digest(p/"settings.json") and code["panel"]==list(panel)
    raw=dest.with_suffix(".private")
    assert code["data"]==digest(raw)
    generated=read(raw)
    assert len(generated)==len(code["last"])==2
    out=[]
    for d,piece in enumerate(generated):
        assert len(piece)==N
        for j,g in enumerate(piece):
            assert len(g["ids"])<=cases.twin.budget(panel[1])
            t=cases.grade(panel,j,g)
            out.append(dict(form=panel[0],request=panel[1],order=panel[2],j=j,draw=d,
                       reply=signature(g),**t))
    assert code["marks"]==signature(out)
    return out


def publish_panel(path,panel,account,initial,request,docs,last,repeat):
    dest=panel_key(path,panel)
    bank=dest.with_suffix(".private")
    if repeat:
        assert dest.exists() and bank.exists()
    all_rows=[dict(form=panel[0],request=panel[1],order=panel[2],j=j,draw=d,reply=signature(g),
                   **cases.grade(panel,j,g)) for d,answers in enumerate(docs) for j,g in enumerate(answers)]
    keep(dest,dict(panel=list(panel),account=account,initial=initial,request=request,
         setup=digest(path/"settings.json"),data=keep(bank,docs),last=last,marks=signature(all_rows)))


def audit(h,cfg,p,get=read):
    rows=[]
    files={}
    account={}
    for panel in PANELS:
        dest=panel_key(p,panel)
        if not dest.exists():
            continue
        m=get(dest)
        assert account.setdefault((panel[0],panel[2]),m["account"])==m["account"]
        z=check_panel(p,panel,get)
        rows.extend(z)
        files[dest.name]=digest(dest)
    if not (p/"single.json").exists():
        return rows,[],[],None
    assert len(rows)==len(PANELS)*N*2
    raw=p/"single.private"
    single=get(p/"single.json")
    assert single["data"]==digest(raw) and single["setup"]==digest(p/"settings.json")
    books=read(raw)
    if cfg["course"]=="frozen":
        base=twin.baseline(h,cfg["actor"],cfg["seed"])
        assert books==old.verify(base,LONG,get)[0]
    marks,numbers=old.audit(LONG,books)
    assert single["metrics"]==signature(marks) and numbers==single["retention"]
    files["single.json"]=digest(p/"single.json")
    totals,paired=cases.pairs(rows)
    doc=dict(setup=digest(p/"settings.json"),records=signature(rows),sources=signature(files),
          coupled=signature(paired),totals=totals,retention=numbers)
    return rows,paired,marks,doc


def examine(h,a,i,v,p,phase,watch):
    cfg=setup(h,a,i,v)
    seal=keep(p/"settings.json",cfg)
    r,mask=actor(h,a,i,v,cfg,watch)
    repeat=phase=="repeat"
    for u in FORMS[::-1] if repeat else FORMS:
        prompts=encode(r.tokens,u)
        contexts=[r.advance(prompts[o,"context"])[1] for o in (0,1)]
        for o in (0,1):
            s=contexts[o]
            before=fingerprint(s)
            for k in REQUESTS:
                panel=(u,k,o)
                path=panel_key(p,panel)
                if path.exists() and not repeat:
                    check_panel(p,panel)
                    if phase=="smoke":
                        return dict(calls=r.net.calls,trial=digest(path))
                    continue
                _,asked=r.advance(prompts[o,k],s)
                snap=twin.ancestor.begin(r,asked)
                start=old.key(snap)
                answers=[]
                ends=[]
                for d in old.DRAWS:
                    noise=draws(i,d,u)[:cases.twin.budget(k)]
                    log,last=old.segment(r,mask,snap,noise)
                    assert old.key(snap)==start and fingerprint(s)==before
                    answers.append(old.decode(r,log))
                    ends.append(old.key(last))
                publish_panel(p,panel,before,start,fingerprint(asked),answers,ends,repeat)
                check_panel(p,panel)
                if phase=="smoke":
                    return dict(calls=r.net.calls,trial=digest(path))
        print(a,i,v,phase,u,r.net.calls,flush=True)
    stories,m=test_single(r,mask,i)
    if repeat:
        assert (p/"single.private").exists() and (p/"single.json").exists()
    marks,numbers=old.audit(LONG,stories)
    data=keep(p/"single.private",stories)
    keep(p/"single.json",dict(setup=seal,**m,data=data,metrics=signature(marks),retention=numbers))
    rows,paired,marks,result=audit(h,cfg,p)
    if repeat:
        assert read(p/"result.json")==result
    keep(p/"result.json",result)
    if repeat:
        keep(p/"restart.json",proof(p))
    print(a,i,v,phase,[(t["form"],t["all_six"]) for t in result["totals"]],flush=True)
    return dict(calls=r.net.calls,trial=digest(p/"result.json"))


@torch.no_grad()
def run(h,a,i,v,phase,attempt):
    assert sys.flags.isolated and not sys.flags.optimize and torch.cuda.is_available()
    assert phase in PHASES and v in cases.LEVELS and a in fit.PARENTS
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
