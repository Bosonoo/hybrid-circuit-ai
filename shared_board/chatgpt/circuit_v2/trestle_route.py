"""TRESTLE. Opposite colour questions branch from each reading of a story."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import argparse
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import trestle_play as page
import portage_play as entry
from trestle_play import (N,torch,read,private,digest,store,conf,setup,signature,exam,fingerprint)
from trestle_cases import (EVALUATION,account,challenge,expected,lock,COURSES,PARENTS,bits)
from violin_cases import TELLINGS,normalize
from mapfold import ROOTS,quartet
from hinge_home import Monitor
from scriptorium_engine import ENGINES,Transition

ARMS=("prior",*COURSES)
IDS=[j for g in ROOTS for j in quartet(g)]
assert N==exam.BATCH==12 and len(IDS)==32
FILES=("trestle_route","trestle_cases","trestle_play","portage_play","violin_run",
       "violin_cases","scriptorium_engine","mapfold","book_reply","refrain_run","hinge_home")


def folder(h,a,i,k):
    return h/("v2trestleroute"+k+a+str(i))


def block(b):
    rows=IDS[N*b:N*(b+1)]
    assert len(rows)
    return rows+IDS[:N-len(rows)],len(rows)


def answer(reader,mask,s,texts,query):
    suffix=" "+query
    for line in texts:
        assert reader.tokens(line)+reader.tokens(suffix)==reader.tokens(line+suffix)
    stamp=fingerprint(s)
    out,_,after=exam.unassisted(reader,mask,s,suffix)
    assert fingerprint(s)==stamp
    return out,after


def route(reader,mask,root,variant,b,review):
    ids,n=block(b)
    text=[account(variant,t,root) for t in ids]
    _,s=reader.advance([[0,1,*reader.tokens(t)] for t in text])
    before=fingerprint(s)
    if review is not None:
        assert fingerprint(review)==before
        s=review
    rows=[]
    for w in EVALUATION[variant][3]:
        for side in (0,1):
            question=challenge(variant,w,side)
            reply,stamp=answer(reader,mask,s,text,question)
            assert len(reply)==N
            rows.extend(dict(j=j,telling=root,edition=variant,wording=w,colour=side,
                 prefix=before,after=stamp,reply=reply[z]) for z,j in enumerate(ids[:n]))
    return rows,s


def grades(tape):
    expected_count=len(EVALUATION)*len(TELLINGS)*len(IDS)*2*3
    assert len(tape)==expected_count
    values={}
    items=[]
    for r in tape:
        j,edition,w,colour,telling=[r[q] for q in ("j","edition","wording","colour","telling")]
        wanted=expected(edition,j,colour)
        other=expected(edition,j,1-colour)
        msg=r["reply"]
        result=normalize(msg["text"])
        ok=msg["reason"]=="end"
        assert msg["reason"] in ("end","limit")
        assert (len(msg["ids"])==exam.LIMIT)==(not ok)
        key=edition,telling,w,j,colour
        assert key not in values and not bits(j)[4]
        trial=dict(edition=edition,telling=telling,wording=w,j=j,colour=colour,
                   right=int(ok and result==wanted),wrong_side=int(ok and result==other),
                   stopped=int(ok),prefix=r["prefix"],after=r["after"],response=signature(msg),
                   word=signature(result),reference=signature(wanted),pieces=len(msg["ids"]))
        items.append(trial)
        values[key]=trial
    scores=[]
    groups=[]
    for edition,(pool,_,_,forms) in enumerate(EVALUATION):
        for s in TELLINGS:
            for j in IDS:
                assert len({values[edition,s,w,j,c]["prefix"] for w in forms for c in (0,1)})==1
            for w in forms:
                names=dict(pool=pool,edition=edition,telling=s,wording=w)
                parts=[]
                for g in ROOTS:
                    pairs=[[values[edition,s,w,j,c] for c in (0,1)] for j in quartet(g)]
                    both=sum(x["right"]*y["right"] for x,y in pairs)
                    part=dict(first=sum(x["right"] for x,_ in pairs),second=sum(y["right"] for _,y in pairs),
                              both=both,complete=int(both==4),
                              identical=sum(int(x["word"]==y["word"]) for x,y in pairs),
                              reversed=sum(x["wrong_side"]*y["wrong_side"] for x,y in pairs),
                              missed_stop=sum(2-x["stopped"]-y["stopped"] for x,y in pairs))
                    groups.append(dict(**names,g=g,**part))
                    parts.append(part)
                totals={k:sum(r[k] for r in parts) for k in parts[0]}
                passed=int(totals["complete"]>=6 and totals["both"]>=24)
                scores.append(dict(**names,n=len(IDS),passed=passed,**totals))
    return items,groups,scores


def evaluate(p,reader,mask,replay):
    # Recompute every answer. Only the first set of twelve states is
    # physically reloaded per account form and vocabulary on restart.
    records=[]
    checkpoints={}
    path=p/"results.json"
    for edition in range(len(EVALUATION)):
        for s in TELLINGS:
            for b in range((len(IDS)+N-1)//N):
                state=None
                name=s+str(edition)
                f=p/(name+".state")
                if replay and not b:
                    assert read(path)["checkpoints"][name]==digest(f)
                    state=torch.load(f,map_location="cpu",weights_only=True)
                rows,z=route(reader,mask,s,edition,b,state)
                records.extend(rows)
                if not b:
                    if not f.exists():
                        assert not replay
                        exam.atomic(f,lambda dest:torch.save(z,dest))
                    snap=torch.load(f,map_location="cpu",weights_only=True)
                    assert fingerprint(snap)==fingerprint(z)
                    checkpoints[name]=digest(f)
    table,groups,scores=grades(records)
    text=p/"choices.private"
    if not text.exists():
        assert not replay
        private(text,records)
    assert read(text)==records
    receipt=dict(settings=digest(p/"settings.json"),responses=digest(text),
                 items=signature(table),groups=signature(groups),scores=scores,
                 checkpoints=checkpoints,replies=len(table))
    if not path.is_file():
        assert not replay
        store(path,receipt)
    assert read(path)==receipt and read(text)==records
    if replay:
        q=p/"restart.json"
        sign=dict(result=digest(path),confirmed=len(table),states=len(checkpoints)*N)
        if not q.exists():
            store(q,sign)
        assert read(q)==sign
    print("Both and groups",[(z["both"],z["complete"]) for z in scores],flush=True)


def specification(a,i,k,weights,tr):
    return dict(actor=a,seed=i,course=k,origin=weights["origin"],model=weights["sha256"],
            checkpoint=weights["checkpoint"],alphabet=weights["alphabet"],count=weights["count"],
            engine=tr.engine,parity=tr.test,lock=lock(),ids=IDS,library=str(torch.__version__),
            files={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


@torch.inference_mode()
def run(h,a,i,k,replay=False,attempt=1,engine="graph"):
    assert sys.flags.isolated and not sys.flags.optimize
    p=folder(h,a,i,k)
    p.mkdir(exist_ok=True)
    stage=p/(("again" if replay else "first")+str(attempt))
    stage.mkdir(exist_ok=False)
    watch=Monitor(stage,"test") if engine!="cpu" else lambda *args:None
    clock=time.monotonic()
    store(stage/"started.json",dict(actor=a,seed=i,course=k,again=int(replay),attempt=attempt,
           engine=engine,code=digest(Path(__file__))))
    try:
        watch(0,True)
        r,port,weights=entry.inherited(h,a,i,"paired") if k=="prior" else page.inherited(h,a,i,k)
        setup("cpu" if engine=="cpu" else "cuda",i)
        tr=Transition(r.net,engine,watch)
        cfg=specification(a,i,k,weights,tr)
        r.net=tr
        target=p/"settings.json"
        if not target.exists():
            assert not replay
            store(target,cfg)
        assert read(target)==cfg
        if k!="prior":
            slot=page.folder(h,a,i,k)
            slot.mkdir(exist_ok=True)
            current=page.settings(h,a,i,k,weights)
            if not (slot/"settings.json").exists():
                store(slot/"settings.json",current)
            assert read(slot/"settings.json")==current
            page.events(slot,r,port.mask,replay)
        evaluate(p,r,port.mask,replay)
        watch(tr.calls+1,True)
        store(stage/"completed.json",dict(started=digest(stage/"started.json"),
               proof=digest(p/("restart.json" if replay else "results.json")),
               setup=digest(target),samples=digest(stage/"samples.jsonl") if engine!="cpu" else "cpu",
               ticks=tr.calls,seconds=time.monotonic()-clock))
    except BaseException as exc:
        if not (stage/"completed.json").exists():
            store(stage/"stopped.json",dict(error=type(exc).__name__,seconds=time.monotonic()-clock))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=ARMS)
    cli.add_argument("--attempt",type=int,default=1)
    cli.add_argument("--engine",choices=ENGINES,default="graph")
    cli.add_argument("--replay",action="store_true")
    run(**vars(cli.parse_args()))
