"""Frozen SCRIPTORIUM, same requests, same random samples, one additional local conductance."""
import argparse
import sys
from pathlib import Path
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_run as src
from scriptorium_run import (N,NEXT,STEP,LIMIT,torch,read,store,digest,signature,DRAWS,PARENTS,
                             prefix,prompts,rolls,private,decode,readout)
import wickliver_cell as cell
from wick import practice,PREFIX,WIDTH
from wicklive_cases import compare,total,checks,PANELS,ALL,WIRES
from endpaper_run import read_state
from endpaper_cool import Paced

COURSE="early"
CODE=("wick","wickliver_cell","wicklive_cases","wickliver_run","endpaper_run","endpaper_cool",*src.FILES)


def folder(h,a,i):
    return h/("v2wickliver"+a+str(i))


def spec(h,a,i,meta):
    p=src.folder(h,a,i,COURSE,"graph")
    assert read(p/"restart.json")==src.proof(p,COURSE) and PREFIX==STEP
    settings=read(p/"settings.json")
    prior=h/("v2wicklive"+a+str(i))
    assert read(prior/"restart.json")["results"]==digest(prior/"result.json")
    assert read(prior/"settings.json")["parent"]==digest(p/"settings.json")
    assert settings["alphabet"]==meta["alphabet"]
    return dict(actor=a,seed=i,tol=cell.TOL,prior=digest(prior/"restart.json"),engine="graph",course=COURSE,model=settings["body"],
                parent=digest(p/"settings.json"),receipt=digest(p/"restart.json"),
                cap=LIMIT,at=STEP,check=NEXT,panels=list(PANELS),arms=list(ALL),
                count=WIDTH,weights=0,gain=cell.GAIN,reference=meta,
                code={x:digest(Path(__file__).with_name(x+".py")) for x in CODE})


def saved(q,panel,d):
    return q/(panel+str(d)+".state")


def freeze(path,z):
    if not path.exists():
        with path.open("xb") as fp:
            torch.save(z,fp)
    exact=torch.load(path,map_location="cpu",weights_only=True)
    assert cell.key(exact)==cell.key(z)
    return exact


def verify_start(reader,mask,i,p,q,panel,d,first,doc,old,rates,restart):
    f=src.m.saved(p,panel,d)
    t=doc["replay"][d]
    assert digest(f)==t["snapshot"]
    x=read_state(f,t["witness"]["start"])
    # Recompute the complete prefix. No text from the stored future enters the trace.
    opening,state=first[d]
    ready=reader.advance([([0] if state is None else [])+[1,*reader.tokens(m),3,2]
                          for m in prompts(panel)],state)
    init=(*ready,torch.ones(N,dtype=torch.bool))
    assert src.key(init)==t["first"]
    u=rolls(i,panel,d)
    head,begin=src.segment(reader,mask,init,u[:STEP])
    assert src.key(x)==src.key(begin)
    for j,b in enumerate(decode(reader,head)):
        r=old[j]["story"]
        assert b["ids"]==r["ids"][:STEP]
        assert old[j].get("opening")== (opening[j] if opening is not None else None)
    path=saved(q,panel,d)
    if restart:
        assert path.is_file()
    snap=freeze(path,(*x,cell.first(head)))
    middle,control=cell.segment(reader,mask,snap,u[STEP:STEP+NEXT],rates,"off")
    assert src.witness(x,middle,control[:3])==t["witness"]
    return snap,head,opening,u,dict(start=cell.key(snap),original=digest(f),
               saved=digest(path),active=int(snap[2].sum()),sham=signature(t["witness"]))


def generate(reader,mask,i,p,q,panel,d,first,doc,old,rates,restart):
    snap,head,opening,u,trace=verify_start(reader,mask,i,p,q,panel,d,first,doc,old,rates,restart)
    out={}
    for arm in WIRES:
        alive=dict(checked=0,max_delta=0.,mismatch=0)
        middle,x=cell.segment(reader,mask,snap,u[STEP:STEP+NEXT],rates,arm,alive)
        trace[arm]=dict(next=signature(middle.tolist()),after=cell.key(x),ticks=len(middle),**alive)
        assert cell.key(snap)==trace["start"]
        if restart:
            continue
        tail,z=cell.segment(reader,mask,x,u[STEP+NEXT:],rates,arm,alive)
        books=decode(reader,torch.cat((head,middle,tail)))
        response=readout(reader,mask,panel,u,z[1])
        out[arm]=[]
        for j,b in enumerate(books):
            item=dict(story=b,**{k:v[j] for k,v in response.items()})
            if opening is not None:
                item["opening"]=opening[j]
            assert (b["reason"]=="limit")==bool(z[2][j])
            out[arm].append(item)
        trace[arm].update(final=cell.key(z),steps=len(middle)+len(tail),all_checks=alive["checked"],worst=alive["max_delta"])
        print(panel,d,arm,len(tail),flush=True)
    return out,trace


def measure(panel,old,books,rates):
    assert set(books)==set(WIRES)
    values={}
    report={}
    for arm in ALL:
        now=books[arm] if arm!="original" else old
        vals,stats=compare(panel,old,now,arm,rates)
        values[arm]=vals
        report[arm]=dict(score=stats,items=signature(vals),outcomes=total(vals))
    return values,report


def basic(q,panel):
    doc=read(q/(panel+".json"))
    trace=doc["traces"]
    for d in DRAWS:
        assert digest(saved(q,panel,d))==trace[d]["saved"]
    return signature([{k:({f:n for f,n in v.items() if f not in ("steps","final","all_checks","worst")}
                       if k in WIRES else v) for k,v in row.items()} for row in trace])


def panel_run(reader,mask,i,p,q,panel,rates,restart):
    old,_,srcdoc=src.verify(p,panel)
    target=q/(panel+".json")
    raw=q/(panel+".private")
    if restart or not target.exists():
        first=prefix(reader,mask,i,panel)
        start=time.monotonic()
        calls=reader.net.calls
        draws=[generate(reader,mask,i,p,q,panel,d,first,srcdoc,old[d],rates,restart) for d in DRAWS]
        traces=[t for b,t in draws]
        if restart:
            assert signature(traces)==basic(q,panel)
        else:
            books={k:[b[k] for b,t in draws] for k in WIRES}
            private(raw,books)
            _,scores=measure(panel,old,books,rates.numpy())
            store(target,dict(panel=panel,source=digest(p/(panel+".json")),proof=digest(raw),
                   config=digest(q/"settings.json"),traces=traces,reports=scores,
                   ticks=reader.net.calls-calls,seconds=time.monotonic()-start))
    doc=read(target)
    assert doc["config"]==digest(q/"settings.json") and doc["source"]==digest(p/(panel+".json"))
    assert doc["proof"]==digest(raw)
    rows,scores=measure(panel,old,read(raw),rates.numpy())
    assert doc["reports"]==scores
    return rows


def receipt(q,scores):
    return dict(settings=digest(q/"settings.json"),results=digest(q/"result.json"),
                panels={k:basic(q,k) for k in PANELS},decision=scores)


@torch.inference_mode()
def run(h,a,i,restart=False,attempt=1):
    assert sys.flags.isolated and not sys.flags.optimize and attempt>0
    p=src.folder(h,a,i,COURSE,"graph")
    q=folder(h,a,i)
    q.mkdir(exist_ok=True)
    phase=("restart" if restart else "main")+str(attempt)
    stage=q/phase
    stage.mkdir(exist_ok=False)
    start=time.monotonic()
    watch=Paced(stage,"test")
    store(stage/"begin.json",dict(actor=a,seed=i,phase=phase,program=digest(Path(__file__))))
    try:
        watch(0,True)
        rates,units,meta=practice(h,i,read)
        cfg=spec(h,a,i,meta)
        r,mask,model=src.load(h,a,i,COURSE,"graph",watch)
        assert model==read(p/"settings.json")
        path=q/"settings.json"
        if not path.exists():
            assert not restart
            store(path,cfg)
        assert read(path)==cfg
        items={arm:[] for arm in ALL}
        for panel in PANELS:
            rows=panel_run(r,mask,i,p,q,panel,torch.from_numpy(rates),restart)
            for arm in ALL:
                items[arm]+=rows[arm]
        decision=checks(items)
        result=dict(decision=decision,totals={k:total(items[k]) for k in ALL},
                    panels={k:digest(q/(k+".json")) for k in PANELS},config=digest(path))
        fp=q/"result.json"
        if not fp.exists():
            assert not restart
            store(fp,result)
        assert read(fp)==result
        watch(r.net.calls+1,True)
        if restart:
            fp=q/"restart.json"
            proof=receipt(q,decision)
            if not fp.exists():
                store(fp,proof)
            assert read(fp)==proof
        store(stage/"finished.json",dict(elapsed=time.monotonic()-start,calls=r.net.calls,
             settings=digest(path),destination=digest(fp),samples=digest(stage/"samples.jsonl"),
             pause=watch.seconds))
        print(a,i,phase,decision,flush=True)
    except BaseException as exc:
        if not (stage/"finished.json").exists():
            store(stage/"stopped.json",dict(seconds=time.monotonic()-start,reason=type(exc).__name__))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    cli.add_argument("--attempt",type=int,default=1)
    run(**vars(cli.parse_args()))
