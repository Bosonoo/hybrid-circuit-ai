"""VERSOR. Replay elected answers from the earlier and changed lessons on matching states."""
from pathlib import Path
import sys
import torch
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import versor_fit as fit
from versor_fit import (before,read,store,signature,digest,orig,edit,ex,task,source)
from verso_run import DOUBLES,Return


def folder(h,a,i,k):
    return h/("v2versorreplies"+k+a+str(i))


def config(h,a,i,k,get=read):
    p=fit.folder(h,a,i,k)
    earlier=before.folder(h,a,i,k)
    cfg=fit.config(h,a,i,k,get)
    assert cfg==get(p/"settings.json")
    rec=get(p/"result.json")
    assert get(p/"restart.json")==dict(source=digest(p/"result.json"),checked=rec["samples"],count=1152)
    assert rec["setup"]==signature(cfg)
    return dict(actor=a,seed=i,course=k,settings=digest(p/"settings.json"),version=digest(Path(__file__)),
          control=digest(earlier/"result.json"),read=digest(Path(before.__file__)),
          fit=digest(p/"result.json"),restored=digest(p/"restart.json"))


def models(h,a,i,k):
    p=fit.folder(h,a,i,k)
    body,light,tiles=orig.world(h,a,i,k)
    return {mode:(source.base.Select(body.reader,body.port,body.pins,
              Return(orig.restore(p,read(p/"settings.json"),mode)),body.polarity),light,tiles)
              for mode in ex.MODES}


def changes(old,trial):
    assert len(old)==len(trial)==720
    out=[]
    for x,y in zip(old,trial,strict=True):
        assert all(x[key]==y[key] for key in ("kind","path","what","j","panel","draw","visits"))
        if x["kind"]=="old" or x["path"]=="direct":
            assert x==y
        if x["kind"]!="real":
            continue
        out.append(dict(**{key:x[key] for key in ("panel","draw","what","j","path")},
                    previous=x["correct"],revised=y["correct"],
                    better=(1-x["correct"])*y["correct"],worse=x["correct"]*(1-y["correct"]),
                    kept_strict=x["strict"]*y["strict"],dropped=x["strict"]*(1-y["strict"]),
                    added=(1-x["strict"])*y["strict"],same=int(x["matched"]==y["matched"])))
    return out


def finish(results,ref,pairs,old):
    doc=before.finish(results,ref,pairs["earlier"])
    interim=edit.decision(pairs,old,doc["scores"],0)
    counts=[]
    for path in before.PATHS:
        for what in (*task.ROLES,"all"):
            group=[r for b in results for r in b["deltas"] if r["path"]==path and what in ("all",r["what"])]
            counts.append(dict(path=path,what=what,n=len(group),
                 **{key:sum(r[key] for r in group) for key in ("previous","revised","better",
                          "worse","kept_strict","dropped","added","same")}))
    return dict(doc,preliminary=interim,deltas=counts)


def proof(q,doc,pairs,old):
    return dict(source=digest(q/"result.json"),both=doc["blocks"],same={m:192 for m in ex.MODES},
                decision=edit.decision(pairs,old,doc["scores"],192))


@torch.inference_mode()
def run(h,a,i,k,restart=False):
    q=folder(h,a,i,k)
    q.mkdir(exist_ok=True)
    reference=before.folder(h,a,i,k)
    cfg=config(h,a,i,k)
    path=q/"settings.json"
    if not restart and not path.exists():
        store(path,cfg)
    assert read(path)==cfg
    writers=models(h,a,i,k)
    pairs=read(fit.folder(h,a,i,k)/"result.json")["pairs"]
    previous=read(reference/"result.json")["scores"]
    results=[]
    for v in task.SPLIT:
        for d in DOUBLES:
            file=q/(v+str(d)+".json")
            old=reference/file.name
            private=file.with_suffix(".private")
            if restart or not file.exists():
                clock=time.monotonic()
                if restart:
                    saved=read(private)
                    now=before.panel(h,a,i,k,writers,v,d,True)
                    for arm,branch in now.items():
                        for what,contact in branch.items():
                            assert contact["chosen"]==saved[arm][what]["chosen"]
                else:
                    new,rows,signals=before.panel(h,a,i,k,writers,v,d,False)
                    delta=changes(read(old)["data"],rows)
                    if not private.exists():
                        source.private(private,new)
                    assert read(private)==new
                    store(file,dict(panel=v,draw=d,proof=digest(private),source=digest(old),
                                    data=rows,contact=signals,deltas=delta))
                print(a,i,k,restart,v,d,round(time.monotonic()-clock,2),flush=True)
            block=read(file)
            assert block["proof"]==digest(private) and block["source"]==digest(old)
            results.append(block)
    doc=finish(results,digest(path),pairs,previous)
    if not restart and not (q/"result.json").exists():
        store(q/"result.json",doc)
    assert read(q/"result.json")==doc
    if restart:
        p=proof(q,doc,pairs,previous)
        if not (q/"restart.json").exists():
            store(q/"restart.json",p)
        assert read(q/"restart.json")==p
    print(a,i,k,restart,read(q/"restart.json")["decision"] if restart else doc["preliminary"],flush=True)


if __name__=="__main__":
    run(**fit.args())
