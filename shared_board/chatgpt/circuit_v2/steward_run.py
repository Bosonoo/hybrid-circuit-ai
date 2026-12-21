"""STEWARD. Free spelling in the old and new histories with a fresh process restart."""
from pathlib import Path
import argparse
import time
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from steward_fit import (parent,folder,settings,deploy,raw_weights,save,SEAL,MODELS,MODES,VIEWS,
                         atomic,read,signature,digest,create,directory)
from steward_cases import ARCHIVE,TESTS,HELD_N
from wholeword_run import (code,resume_path,prefix,collect,group_by_turns,BATCH,OTHER,CAP,Stream)


def program():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
               ("steward_run","wholeword_run","wholeword_cell","steward_cell","steward_cases")}


def schedule(cfg,jobs,reference):
    return dict(base=signature(cfg),reference=reference,weights=jobs,code=program(),batch=BATCH,
                old=OTHER,cap=CAP,probes=[8*j+(j%8) for j in range(HELD_N)])


def verified(root,arm,i):
    d=folder(root,arm,i)
    src=directory(root,arm,i)
    body,port,old,base=parent(root,arm,i)
    cfg=settings(arm,i,base,read(src/"local"/"result.json"))
    assert cfg==read(d/"settings.json")
    assert read(d/"trained.json")==dict(config=signature(cfg),lesson=digest(d/"lesson.json"),
        runs={x:digest(d/x/"result.json") for x in MODES})
    actors={"original":old}
    jobs={"original":raw_weights(old)}
    for mode in VIEWS[1:]:
        actors[mode],jobs[mode]=deploy(d,mode,cfg)
    assert jobs["row"]==jobs["rotate"] and jobs["original"]==cfg["origin"]
    reference=read(src/"check"/"result.json")["outputs"]
    check=d/"check"
    return check,body,port,actors,schedule(cfg,jobs,reference)


def snapshot(p,charge,create_file):
    if create_file and not p.exists():
        atomic(p,lambda f:torch.save({k:tuple(v) for k,v in charge.items()},f))
    current=torch.load(p,map_location="cpu",weights_only=True)
    assert set(current)==set(VIEWS)
    return {k:Stream(*v) for k,v in current.items()}


def repeat(out,body,port,actors,panel,params,restart):
    # One continuation per distinct reworded account, covering all eight branches.
    saved={}
    proof={}
    for j in range(0,HELD_N,BATCH):
        subset=params["probes"][j:j+BATCH]
        assert len(subset)==BATCH
        p=out/("before"+str(j)+".pt")
        questions=[panel[k]["turns"][-1] for k in subset]
        if not restart:
            prior=prefix(body.net,port,actors,[panel[k]["turns"][:-1] for k in subset])
            reference=snapshot(p,prior,True)
            assert all(code(prior[k])==code(reference[k]) for k in actors)
        else:
            prior=snapshot(p,None,False)
        details=resume_path(body,port,actors,prior,questions)
        for k,x in details.items():
            assert len(x["steps"])==10 and len(x["interruptions"])==64
        saved[str(j)]=dict(snapshot=digest(p),continuations=details)
        proof[str(j)]={mode:signature(x) for mode,x in details.items()}
    if not restart:
        save(out/"replay.json",saved)
    else:
        assert saved==read(out/"replay.json")
    return proof


def generate(root,arm,seed):
    where,reader,port,nets,params=verified(root,arm,seed)
    where.mkdir(exist_ok=True)
    save(where/"settings.json",params)
    _,panels,lock=create(root)
    assert signature(lock)==SEAL
    base=directory(root,arm,seed)/"check"/"answers.private"
    assert digest(base)==params["reference"]
    original=read(base)
    proofs={}
    for label,rows in panels.items():
        log=where/(label+".json")
        file=where/(label+".private")
        if not log.exists():
            t=time.monotonic()
            records=[None]*len(rows)
            for ids in group_by_turns([q["turns"] for q in rows]):
                messages=[rows[j]["turns"] for j in ids]
                history=prefix(reader.net,port,nets,[x[:-1] for x in messages])
                answers,_=collect(reader,port,nets,history,("live",),[x[-1] for x in messages],
                                    OTHER if label=="other" else CAP,False)
                for j,r in zip(ids,answers,strict=True):
                    if label in ARCHIVE:
                        assert r["original"]==original[label][j]["local"]
                        assert r["parent"]==original[label][j]["parent"]
                    records[j]=r
            assert all(records)
            save(file,records)
            assert all(raw_weights(net)==params["weights"][k] for k,net in nets.items())
            elapsed=time.monotonic()-t
            save(log,dict(settings=signature(params),panel=label,values=digest(file),
                          cases=len(records),seconds=elapsed))
            print(arm,seed,label,len(records),round(elapsed,1),flush=True)
        entry=read(log)
        assert entry["values"]==digest(file) and entry["settings"]==signature(params)
        proofs[label]=digest(log)
    scored=repeat(where,reader,port,nets,panels["reworded"],params,False)
    save(where/"result.json",dict(cfg=signature(params),proof=proofs,continued=scored,
                                  replay=digest(where/"replay.json")))


def verify(root,arm,seed):
    where,reader,port,actors,params=verified(root,arm,seed)
    assert read(where/"settings.json")==params
    before=read(where/"result.json")
    assert before["cfg"]==signature(params) and before["replay"]==digest(where/"replay.json")
    _,panels,lock=create(root)
    assert signature(lock)==SEAL
    saved=repeat(where,reader,port,actors,panels["reworded"],params,True)
    assert saved==before["continued"]
    save(where/"restart.json",dict(earlier=digest(where/"result.json"),proof=signature(saved),
                   histories=HELD_N,models=len(actors),updates=10))
    print(arm,seed,len(actors),HELD_N,"replayed")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("arm",choices=MODELS)
    a.add_argument("seed",type=int,choices=(1,2,3))
    a.add_argument("stage",choices=("generate","verify"))
    q=a.parse_args()
    with torch.inference_mode():
        (generate if q.stage=="generate" else verify)(q.root,q.arm,q.seed)
