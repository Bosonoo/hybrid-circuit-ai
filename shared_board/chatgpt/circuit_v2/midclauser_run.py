"""MIDCLAUSER. The new decision has no route back to the sampled story."""
from pathlib import Path
import argparse
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import time
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midclauser_cell as c
import midclause_run as first_run
from midclause_run import arrange,draw
import motif_run as parent
from motif_run import old,run as g,m,digest,take,H,PARENTS,origin,signature,put,checksum
from book_reply import where

FILES=("midclauser_run","midclauser_cell","midclause_run","midclause_cell","motif_run","motif_cell","scriptorium_run",
       "scriptorium_engine","midstream_run","book_reply","hinge_home")


def folder(a,i):
    return H/("v2midclauser"+a+str(i))


def spec(a,i):
    root=origin(a,i)
    base=parent.folder(a,i)
    cfg=parent.spec(a,i)
    assert cfg==take(base/"settings.json")
    assert take(base/"restart.json")==parent.repeat(base,take(base/"result.json"))
    x=first_run.folder(a,i)
    old=take(x/"result.json")
    assert old==first_run.combine(x,take(x/"settings.json"))
    assert digest(x/"result.json")==take(x/"restart.json")["result"]
    return dict(forecasts=digest(x/"restart.json"),rate=c.RATE,strong=c.STRONG,actor=a,seed=i,source=signature(cfg),replay=digest(base/"restart.json"),
       settings=digest(root/"settings.json"),body=cfg["body"],panels=list(m.HELD),
       rare=c.RARE,peak=c.PEAK,shift=c.SHIFT,cut=c.CUT,arms=list(c.ARMS),temp=g.TEMP,
       alphabet=take(root/"settings.json")["alphabet"],software=str(torch.__version__),numpy=str(np.__version__),
       scripts={n:digest(Path(__file__).with_name(n+".py")) for n in FILES})


def keep(p,x):
    if not p.exists():
        with p.open("xb") as f:
            np.save(f,x,allow_pickle=False)
    assert np.array_equal(np.load(p,allow_pickle=False),x)
    return checksum(x)


def panel(r,mask,wire,a,i,v):
    p=origin(a,i)
    verified=parent.panel(m.rc.alphabet(),p,r.codec,v)
    docs,_,record=old.verify(p,v,take)
    names=[[old.named(v,t,b) for t,b in zip(old.cases(v),draws,strict=True)] for draws in docs]
    first=g.prefix(r,mask,i,v)
    original=take(first_run.folder(a,i)/(v+".json"))
    refs={(x["draw"],x["j"]):x for x in original["rows"] if x["arm"]=="both"}
    traces=[]
    partial=[]
    rows=[]
    for d,books in enumerate(docs):
        z=verified[d*g.N:(d+1)*g.N]
        plan=[arrange(r,book,v,z[j][1],names[d][j],names[1-d][j],j) for j,book in enumerate(books)]
        rec=record["replay"][d]
        assert rec["draw"]==d
        raw,post,path=draw(r,mask,wire,i,v,d,first,books,rec,plan)
        traces.append(dict(draw=d,samples=len(raw),story=rec["state"],projected=checksum(raw),
             extra=checksum(path),introduced=checksum(post)))
        assert traces[-1]==original["draws"][d]
        currents=[]
        for j,(info,x) in enumerate(z):
            u=plan[j]
            seq=raw[u["t"],j]
            intr=path[u["mid"],j]
            currents.append(np.concatenate((seq,intr,post[j:j+1])))
            past,_=c.history(books[j])
            peer=c.history(docs[1-d][j],m.CUT)[1]
            assert len(past)==len(seq)
            short=None
            for arm in c.ARMS:
                y=c.count(arm,x,u["letters"],seq,u["alternate"],post[j],intr,u["starts"],past,peer,m.NEW[j%4])
                if arm=="earlier":
                    short=y
                if arm=="first":
                    assert short==y
                if arm=="both":
                    assert dict(arm=arm,**info,**y)==refs[d,j]
                rows.append(dict(arm=arm,**info,**y))
        # Cache only the capital-channel projections, never original tokens or text.
        arr=np.concatenate(currents)
        partial.append(dict(draw=d,rows=len(arr),projection=keep(folder(a,i)/(v+str(d)+".npy"),arr)))
        print(v,d,len(raw),flush=True)
    return dict(rows=rows,draws=traces,channels=partial)


def combine(p,s,read=take):
    allrows=[r for v in m.HELD for r in read(p/(v+".json"))["rows"]]
    assert len(allrows)==4*g.N*len(c.ARMS)
    out=c.summary(allrows)
    baseline=read(first_run.folder(s["actor"],s["seed"])/"result.json")["summary"]["both"]
    assert out["both"]==baseline and out["first"]==out["earlier"]
    return dict(settings=signature(s),sources={v:signature(read(p/(v+".json"))) for v in m.HELD},
                trials=signature(allrows),summary=out,qualified=c.gate(out))


@torch.inference_mode()
def main(a,i,restart,attempt):
    assert sys.flags.isolated and not sys.flags.optimize
    cfg=spec(a,i)
    p=folder(a,i)
    p.mkdir(exist_ok=True)
    stage=p/(("again" if restart else "main")+str(attempt))
    stage.mkdir(exist_ok=False)
    now=time.monotonic()
    watch=g.Monitor(stage,"test")
    g.store(stage/"begin.json",dict(arm=a,seed=i,again=int(restart),attempt=attempt,lock=signature(cfg)))
    try:
        watch(0,True)
        r,mask,meta=g.load(H,a,i,"open","graph",watch)
        assert meta==take(origin(a,i)/"settings.json")
        wire=c.wiring(r.decode)
        cfg["wiring"]=signature(wire.tolist())
        put(p/"settings.json",cfg,restart)
        for v in m.HELD:
            if restart or not (p/(v+".json")).exists():
                report=panel(r,mask,wire,a,i,v)
                put(p/(v+".json"),report,restart)
        out=combine(p,cfg)
        put(p/"result.json",out,restart)
        watch(r.net.calls+1,True)
        done=dict(seconds=time.monotonic()-now,ticks=r.net.calls,
              begin=digest(stage/"begin.json"),samples=digest(stage/"samples.jsonl"),
              result=digest(p/"result.json"),settings=digest(p/"settings.json"))
        g.store(stage/"completed.json",done)
        if restart:
            put(p/"restart.json",dict(result=done["result"],settings=done["settings"],
                     trials=out["trials"],panels=out["sources"],ticks=r.net.calls))
        print(a,i,out["qualified"],[(k,v["hit"],v["alarm"]) for k,v in out["summary"].items()])
    except BaseException as e:
        if not (stage/"completed.json").exists():
            g.store(stage/"stopped.json",dict(seconds=time.monotonic()-now,reason=type(e).__name__))
        raise


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("a",choices=PARENTS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("--restart",action="store_true")
    ap.add_argument("--attempt",type=int,default=1)
    main(**vars(ap.parse_args()))
