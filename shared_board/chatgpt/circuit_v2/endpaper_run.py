"""ENDPAPER. Restore at 32 and continue on the original graph. Save private end states."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_run as src
from scriptorium_run import read,store,private,signature,digest,N,STEP,NEXT,LIMIT,torch
from endpaper_cases import AT,FIELDS,DOUBLES,COURSES,PARENTS,PANEL,lock,observed,gate,report

CODE=("endpaper_run","endpaper_cases")


def folder(h,a,i,k):
    return h/("v2endpaper"+k+a+str(i))


def original(h,a,i,k):
    return src.folder(h,a,i,k,"graph")


def spec(h,a,i,k):
    p=original(h,a,i,k)
    assert read(p/"restart.json")==src.proof(p,k)
    return dict(actor=a,seed=i,course=k,graph=digest(p/"settings.json"),
             proof=digest(p/"restart.json"),source=digest(p/"restart1"/"finished.json"),
             exam=lock(),cuts=list(AT),engine="graph",cap=12,
             code={s:digest(Path(__file__).with_name(s+".py")) for s in CODE})


def at(q,panel,d):
    return q/(panel+str(d)+".state")


def read_state(path,expected):
    z=torch.load(path,map_location="cpu",weights_only=True)
    assert src.key(z)==expected and len(z[2])==N
    return z


def branch(r,mask,i,panel,d,z):
    before=src.key(z)
    answers=src.readout(r,mask,panel,src.rolls(i,panel,d),z[1])
    assert src.key(z)==before and set(answers)==set(FIELDS)
    return answers


def continuation(log,books):
    # Check what was actually produced after the saved state. Stopped rows
    # have -1 in the tape and are never advanced by the parent's integrator.
    assert log.shape[1:]==(N,2)
    for j,b in enumerate(books):
        row=b["story"]
        target=(row["ids"]+([3] if row["reason"]=="end" else []))[STEP:]
        assert len(target)<=len(log)
        assert log[:,j,0].tolist()==target+[-1]*(len(log)-len(target))
        assert int(log[len(target):,j,1].sum())==0
    return int(log[:,:,0].ge(0).sum())


def generate(r,mask,i,panel,d,p,q,books,entry):
    snap=src.m.saved(p,panel,d)
    assert digest(snap)==entry["snapshot"] and d==entry["draw"]
    z=read_state(snap,entry["witness"]["start"])
    answers={}
    states={}
    traces=[]
    signals=src.rolls(i,panel,d)
    last=STEP
    for tick in (STEP,STEP+NEXT,*AT[1:]):
        if tick>STEP:
            log,t=src.segment(r,mask,z,signals[last:tick])
            if tick==STEP+NEXT:
                assert entry["witness"]==src.witness(z,log,t)
            z=t
            traces.append(log)
            last=tick
        if tick in AT:
            answers[str(tick)]=branch(r,mask,i,panel,d,z)
            states[str(tick)]=src.key(z)
    assert states[str(LIMIT)]==entry["state"]
    tape=torch.cat(traces,0)
    steps=continuation(tape,books)
    src.checkpoint(at(q,panel,d),z)
    return answers,dict(draw=d,states=states,active=steps,length=len(tape),
           first=digest(snap),final=digest(at(q,panel,d)),trace=signature(tape.tolist()))


def records(panel,books,answers):
    out=[]
    for d in DOUBLES:
        for t,b in zip(src.cases(panel),books[d],strict=True):
            out.append(observed(t,d,panel,answers[d],b))
    assert len(out)==2*N
    return out


def verify_panel(q,p,panel,get=read):
    rec=get(q/(panel+".json"))
    assert rec["setup"]==digest(q/"settings.json")
    assert rec["input"]==digest(p/(panel+".json"))
    b=p/(panel+".private")
    v=q/(panel+".private")
    old=get(p/(panel+".json"))
    assert old["proof"]==digest(b) and rec["answers"]==digest(v)
    docs=read(b)
    answers=read(v)
    rows=records(panel,docs,answers)
    assert signature(rows)==rec["items"]
    for d in DOUBLES:
        x=rec["entries"][d]
        y=old["replay"][d]
        assert x["draw"]==d and x["final"]==digest(at(q,panel,d))
        assert x["first"]==y["snapshot"] and x["states"]["32"]==y["witness"]["start"]
        assert x["states"][str(LIMIT)]==y["state"]
        assert x["active"]==sum(max(0,len(b["story"]["ids"])+int(b["story"]["reason"]=="end")-STEP)
                                for b in docs[d])
    return rows,rec,answers


def make_panel(r,mask,i,p,q,panel):
    path=q/(panel+".json")
    if not path.exists():
        start=time.monotonic()
        books,_,doc=src.verify(p,panel)
        pairs=[generate(r,mask,i,panel,d,p,q,books[d],doc["replay"][d]) for d in DOUBLES]
        ans=[a for a,_ in pairs]
        entries=[e for _,e in pairs]
        data=q/(panel+".private")
        rows=records(panel,books,ans)
        if not data.exists():
            private(data,ans)
        assert read(data)==ans
        store(path,dict(setup=digest(q/"settings.json"),input=digest(p/(panel+".json")),
             panel=panel,entries=entries,answers=digest(data),items=signature(rows),
             elapsed=time.monotonic()-start))
    return verify_panel(q,p,panel)[0]


def finish(q,rows):
    assert len(rows)==96
    return dict(setup=digest(q/"settings.json"),sources={x:digest(q/(x+".json")) for x in PANEL},
                cases=signature(rows),counts=report(rows),decision=gate(rows))


def receipt(q,doc):
    return dict(source=digest(q/"result.json"),setup=digest(q/"settings.json"),trials=96,
           replies=2*96*len(FIELDS),states=[digest(at(q,k,d)) for k in PANEL for d in DOUBLES],
           decision=doc["decision"])


def restore(r,mask,i,p,q):
    rows=[]
    for panel in PANEL:
        added,rec,answers=verify_panel(q,p,panel)
        rows.extend(added)
        for d in DOUBLES:
            z=read_state(at(q,panel,d),rec["entries"][d]["states"][str(LIMIT)])
            assert branch(r,mask,i,panel,d,z)==answers[d][str(LIMIT)]
            start=read_state(src.m.saved(p,panel,d),rec["entries"][d]["states"]["32"])
            assert branch(r,mask,i,panel,d,start)==answers[d]["32"]
    doc=finish(q,rows)
    assert read(q/"result.json")==doc
    proof=receipt(q,doc)
    if not (q/"restart.json").exists():
        store(q/"restart.json",proof)
    assert proof==read(q/"restart.json")
    return doc


@torch.inference_mode()
def run(h,a,i,k,restart=False,attempt=1):
    assert sys.flags.isolated and not sys.flags.optimize and attempt>0
    p,q=original(h,a,i,k),folder(h,a,i,k)
    q.mkdir(exist_ok=True)
    path=q/"settings.json"
    label=("restart" if restart else "main")+str(attempt)
    stage=q/label
    stage.mkdir(exist_ok=False)
    start=time.monotonic()
    watch=src.Monitor(stage,"test")
    store(stage/"begin.json",dict(actor=a,seed=i,course=k,phase=label,entry=digest(Path(__file__))))
    try:
        watch(0,True)
        settings=spec(h,a,i,k)
        r,mask,config=src.load(h,a,i,k,"graph",watch)
        assert config==read(p/"settings.json")
        if not path.exists():
            assert not restart
            store(path,settings)
        assert read(path)==settings
        if restart:
            doc=restore(r,mask,i,p,q)
        else:
            rows=[]
            for panel in PANEL:
                extra=make_panel(r,mask,i,p,q,panel)
                rows+=extra
                print(a,i,k,panel,len(extra),r.net.calls,flush=True)
            doc=finish(q,rows)
            if not (q/"result.json").exists():
                store(q/"result.json",doc)
            assert read(q/"result.json")==doc
        watch(r.net.calls+1,True)
        store(stage/"finished.json",dict(setup=digest(path),result=digest(q/"result.json"),
              elapsed=time.monotonic()-start,calls=r.net.calls,samples=digest(stage/"samples.jsonl")))
        print(a,i,k,label,doc["decision"],flush=True)
    except BaseException as exc:
        if not (stage/"finished.json").exists():
            store(stage/"stopped.json",dict(seconds=time.monotonic()-start,reason=type(exc).__name__))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=COURSES)
    cli.add_argument("--restart",action="store_true")
    cli.add_argument("--attempt",type=int,default=1)
    run(**vars(cli.parse_args()))
