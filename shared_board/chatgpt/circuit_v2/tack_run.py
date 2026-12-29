"""Compare Direct and continued decision pathways on the same two frozen starting states."""
from pathlib import Path
from contextlib import contextmanager
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seamark_run as ref
import tack_fit as fit
from tack_fit import cases,torch,guard,place,setup,pin,sha,read,save,fingerprint,ARMS
from seamark_run import parent,sim,lab,identity,grouped,deck,before
from pilothouse_run import examiner
from pilothouse_report import utterance

PANELS=("early","late",*cases.PANELS)
CHECK=(1,12)
N=24


def item(i,n,p):
    assert p in PANELS and 0<=n<N
    if p in cases.PANELS:return cases.block(i,n,p)
    where=-4 if p=="early"else -2
    rows=[]
    for y in (2,3):
        case=cases.trace.key(i)[2*n+y-2]
        line=deck(i)[case[p]]["turns"][where]
        assert line[0]=="route"and pin(line[1])==case["statement"]
        rows.append(cases.active(line[1],y,case["words"][0]))
    return rows


def stamp(h,i):
    history=ref.cfg(h,i)
    assert pin(cases.audit(i))==fit.STAMP[i-1]
    controls={}
    models={}
    for a in ARMS:
        m,note=fit.load(h,i,a)
        assert not m.training and not any(p.requires_grad for p in m.parameters())
        models[a]=m
        controls[a]=dict(record=pin(note),params=fingerprint(m.state_dict()))
    assert len({c["params"]for c in controls.values()})==len(ARMS)
    cfg=dict(seed=i,parent=pin(history),inputs=fit.STAMP[i-1],pack=history["package"],
             code=sha(Path(__file__)),sensors=pin(fit.code()),controls=controls)
    return cfg,history,models


def references(h,i,n,cfg):
    rel={}
    for y in (2,3):
        info=cases.trace.key(i)[2*n+y-2]
        for p in ("early","late"):
            rel[p,y]=ref.source(h,i,info[p],cfg)[0]
    assert rel["early",2]["history"][:-4]==rel["late",2]["history"][:-4]
    assert rel["early",3]["history"][:-4]==rel["early",2]["history"][:-4]
    assert rel["late",3]["history"][:-2]==rel["late",2]["history"][:-2]
    return rel


def states(actor,i,n,rel):
    """Use the original writer free run through account and through story, then keep both."""
    source=rel["late",2]
    origin=cases.trace.key(i)[2*n]
    seq=deck(i)[origin["late"]]["turns"][:-2]
    state=None
    saved={}
    with before.cell.linked(actor,"coupled")as unit:
        for k,(role,text)in enumerate(seq):
            answer,state,_,pulse=parent.step(actor.author,unit,text,state,"coupled")
            assert answer==source["history"][k]and pulse==source["reads"][k]
            if role in ("account","story"):
                name="early" if role=="account"else"late"
                saved[name]=state
    assert len(saved)==2
    for p,loc in (("early",-4),("late",-2)):
        for y in (2,3):assert fingerprint(saved[p])==rel[p,y]["history"][loc]["before"]
    return saved


@contextmanager
def inject(actor,model):
    original=actor.author.command
    actor.author.command=model
    try:
        with before.cell.linked(actor,"coupled")as unit:
            yield unit
    finally:
        actor.author.command=original


def examine(author,turn,scores,case,line):
    # All quantities below are measured after the writer has finished responding.
    text,y,key=line
    rank=author.sample[1][0]
    who=cases.label(text,y)
    if y>=2:
        target=case["words"][case["length"]]
        diag=examiner(author,scores,target)
        opposite=examiner(author,scores,case["words"][-1 if y==2 else 1])
        margin=min(diag["gap"])
        correct=int(margin>1.e-6)
        rival=int(min(opposite["gap"])>1.e-6)
        sign=float(rank[who]-rank[cases.label(text,5-y)])
        exact=int(turn["reply"]["ended"]and turn["reply"]["text"].strip().lower()==target.lower())
    else:
        assert y==1 and key==who==-1
        margin=sign=correct=rival=exact=0
    assert rank.argmax().item()==turn["rank"]
    detail=utterance(turn)
    assert detail["request"]==pin(text)
    return dict(**detail,goal=y,requested=who,expected=key,length=case["length"]if y>=2 else 0,
                lead=round(1.e6*sign),gap=round(1.e6*margin),internal=correct,rival=rival,
                exact=exact,drives=pin(turn["prob"]),rank=fingerprint(rank))


def trial(actor,models,h,i,n,history,rev,clock):
    rel=references(h,i,n,history)
    saved=states(actor,i,n,rel)
    key=fingerprint(saved)
    results={}
    step=-1 if rev else 1
    for a in ARMS[::step]:
        pieces={}
        with inject(actor,models[a])as unit:
            for p in PANELS[::step]:
                order=item(i,n,p)
                state=saved["late"if p=="late"else"early"]
                basis=fingerprint(state)
                notes={}
                for j in range(len(order))[::step]:
                    text=order[j][0]
                    reply,_,scores,charge=parent.step(actor.author,unit,text,state,"coupled")
                    assert reply["before"]==basis==fingerprint(state)
                    if a=="direct" and p in ("early","late"):
                        r=rel[p,2+j]
                        idx=-4 if p=="early"else -2
                        assert reply==r["history"][idx] and charge==r["reads"][idx]
                    y=order[j][1]
                    info=cases.trace.key(i)[2*n+int(y==3)]
                    notes[j]=examine(actor.author,reply,scores,info,order[j])
                pieces[p]=[notes[k]for k in range(len(order))]
                guard(place(h,i),clock)
        results[a]={p:pieces[p]for p in PANELS}
    assert key==fingerprint(saved)
    return dict(states=key,readings={a:results[a]for a in ARMS})


def path(d,n,mode):
    assert 0<=n<N and mode in ("check","exam","repeat")
    x=d/f"{mode}_{n}.json"
    assert x.resolve()==x
    return x


def verified(d,n,mode,cfg):
    x=lab.sealed(path(d,n,mode))
    z=x["proof"]
    assert (z["cfg"],z["n"])==(pin(cfg),n)
    assert tuple(z["readings"])==ARMS or set(z["readings"])==set(ARMS)
    for arm,panels in z["readings"].items():
        assert set(panels)==set(PANELS)
        for p,group in panels.items():
            assert len(group)==(8 if p in cases.PANELS else 2)
    if mode=="repeat":assert z==verified(d,n,"exam",cfg)["proof"]
    if mode=="exam" and n in CHECK:assert z==verified(d,n,"check",cfg)["proof"]
    return x


@torch.no_grad()
def run(h,i,mode):
    start=time.monotonic()
    d=place(h,i)
    guard(d,start)
    cfg,history,models=stamp(h,i)
    if mode!="check":
        for j in CHECK:verified(d,j,"check",cfg)
    actor,receipt=grouped(lambda:lab.load(h,i,"returning","joint"))
    assert receipt["sha"]==cfg["pack"]
    assert fingerprint(actor.author.command.state_dict())==cfg["controls"]["direct"]["params"]
    base=identity(actor)
    reversed_=mode=="repeat"
    schedule=CHECK if mode=="check"else list(range(N))[::-1 if reversed_ else 1]
    total=0.
    with sim.model.routed(actor.author.net,"slow"):
        for j in schedule:
            dest=path(d,j,mode)
            if not dest.is_file():
                t=time.monotonic()
                result=dict(n=j,cfg=pin(cfg),**trial(actor,models,h,i,j,history,reversed_,start))
                if reversed_:assert verified(d,j,"exam",cfg)["proof"]==result
                if j in CHECK and mode=="exam":assert verified(d,j,"check",cfg)["proof"]==result
                guard(d,start,4*2**20)
                save(dest,dict(proof=result,digest=pin(result),seconds=time.monotonic()-t))
            total+=verified(d,j,mode,cfg)["seconds"]
            assert total<3600
            print("TACK",mode,i,j,round(total,2),flush=True)
    assert identity(actor)==base and parent.cell.parent.offer is parent.cell.ORIGINAL
    assert all(cfg["controls"][a]["params"]==fingerprint(models[a].state_dict())for a in ARMS)
    guard(d,start)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
