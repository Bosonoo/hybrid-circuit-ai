"""BOOKENDR. Same simulated full page, bounded deposits. Never actuate a real desktop."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookendr_cell as wiring
import bookend_run as base
import closeread_run as diagnosis
from bookend_run import (task,PARENTS,read,store,signature,digest,restore_state,
            checkpoint,play,save,replay_existing,replay_scene,fingerprint)

FILES=tuple(dict.fromkeys(("bookendr_run","bookendr_cell","closeread_run","closeread_cases",*base.CODE)))


def folder(h,a,i):
    return h/("v2bookendr"+a+str(i))


def spec(h,a,i,get=read):
    p=base.folder(h,a,i)
    q=diagnosis.folder(h,a,i)
    prior=get(p/"settings.json")
    assert all(prior[r]==v for r,v in base.settings(h,a,i,get).items())
    assert get(p/"restart.json")["file"]==digest(p/"result.json")
    assert get(q/"restart.json")==diagnosis.proof(q,get(q/"result.json"))
    return dict(actor=a,seed=i,control=digest(p/"restart.json"),optics=digest(q/"restart.json"),
        setup=signature(prior),protocol=task.lock(),width=wiring.LIMIT,engine=str(torch.__version__),
        code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def compare(now,prior,book,old_book,expected,j):
    a,b=now["result"],prior["result"]
    assert a["asks"]==b["asks"] and a["seen"]==b["seen"] and a["denied"]==b["denied"]
    status=book["own"]["receipt"]
    earlier=old_book["own"]["receipt"]
    looked=bool(a["seen"])
    ref=expected["answers"]["name"]["eight"][j] if looked else None
    prediction=ref["text"] if looked else old_book["own"]["text"]
    return dict(net=a["ordinary"]-b["ordinary"],gain=a["ordinary"]*(1-b["ordinary"]),
        harm=b["ordinary"]*(1-a["ordinary"]),restored=b["hurt"]*a["ordinary"],
        kept=b["strict"]*a["strict"],prior=b["strict"],before=b["ordinary"],
        matched=int(book["own"]["text"]==prediction),ran=len(now["ran"]),reused=4-len(now["ran"]),
        actions=status["ticks"],prior_ticks=earlier["ticks"],calls=status["page_calls"],
        alternate=int(a["followed"]),attempted=status["total_raw"],applied=status["applied"],
        held=status["down"],wrong=status["wrong"],edge=status["double"],
        misses=status["misses"],dropped=status["dropped"],revealed=status["appeared"])


def read_prior(p,v,d,j,cfg,get=read):
    header=p/(base.token(v,d,j)+".json")
    old=get(header)
    assert old==replay_existing(header,cfg)
    return header,old,read(header.with_suffix(".private"))


def trial(h,a,i,v,d,j,world,pack,expected,restart):
    cfg,actors,tiles=world
    p=folder(h,a,i)
    key=base.token(v,d,j)
    target=p/(key+".json")
    q=base.folder(h,a,i)
    path,old,prior=read_prior(q,v,d,j,read(q/"settings.json"))
    if target.is_file() and not restart:
        rec=replay_existing(target,cfg)
        return rec,compare(rec,old,read(target.with_suffix(".private")),prior,expected,j)
    if restart:
        replay_existing(target,cfg)
    z,books,pages,reference=pack
    start=base.before(actors["own"],books[d][j],z,v,j,d,i)
    assert base.source.src.key(z)==reference["initial"]==old["source"]
    assert old["memory"]==fingerprint(start)
    row=task.page(v,j,d)
    if j in task.PILOT:
        dest=target.with_suffix(".pt")
        if restart:
            assert dest.is_file()
        stamp=checkpoint(dest,(start,(0.,0.)))
        if restart:
            start=restore_state(dest)[0]
    else:
        stamp=""
    inputs=dict(own=pages[d][j],deny=pages[d][j],blank="",other=pages[1-d][j])
    answers={}
    actions={}
    fresh=[]
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as early:
        for k in task.MODES:
            before=prior[k]["receipt"]
            if j in task.PILOT or k=="own" or (k=="other" and before["page_calls"]):
                policy=actors["deny" if k=="deny" else "own"]
                tape,doc=play(policy,tiles,row,start,inputs[k])
                fresh.append(k)
            else:
                assert k=="blank" or not before["page_calls"]
                tape,doc=early[k],prior[k]
                replay_scene(tiles,row,"read",None,inputs[k],tape,before,doc["text"])
            after=doc["receipt"]
            assert all(before[x]==after[x] for x in ("first","visible","appeared"))
            n=before["appeared"] if before["appeared"]>=0 else before["ticks"]
            assert np.array_equal(early[k][:n],tape[:n])
            if not before["page_calls"] or k=="blank":
                assert prior[k]==doc and np.array_equal(early[k],tape)
            answers[k]=doc
            actions[k]=tape
    for k in ("blank","other"):
        s=answers[k]["receipt"]
        n=s["appeared"] if s["appeared"]>=0 else s["ticks"]
        assert np.array_equal(actions["own"][:n],actions[k][:n])
    controls,summary=base.evidence(v,d,j,books,answers)
    record=dict(config=signature(cfg),panel=v,draw=d,j=j,route=signature(row),saved=stamp,
        source=old["source"],memory=fingerprint(start),letters=len(inputs["own"]),
        previous=digest(path),controls=controls,result=summary,ran=fresh)
    save(target,record,actions,answers)
    rec=replay_existing(target,cfg)
    return rec,compare(rec,old,answers,prior,expected,j)


def finish(cfg,records,changes):
    x=base.finish(cfg,records)
    y={key:sum(r[key] for r in changes) for key in
       ("ran","reused","net","gain","harm","restored","kept","prior","before","matched","actions","prior_ticks")}
    return dict(**x,comparison=y,changed=signature(changes))


@torch.inference_mode()
def run(h,a,i,phase):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    cfg=spec(h,a,i)
    earlier,actors,tiles=base.construct(h,a,i)
    assert signature(earlier)==cfg["setup"]
    author=actors["own"].net.writer
    assert actors["deny"].net.writer is author
    wiring.restrict(author.field)
    world=cfg,actors,tiles
    if not (p/"settings.json").exists():
        assert phase=="pilot"
        store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    records=[]
    measures=[]
    for v in task.PANEL:
        for d in task.ROWS:
            q=diagnosis.folder(h,a,i)/(v+str(d)+".json")
            assert read(q)["proof"]==digest(q.with_suffix(".private"))
            expected=read(q.with_suffix(".private"))
            pack=base.sources(h,a,i,v,d)
            for j in (task.COHORT if phase=="all" else task.PILOT):
                t=time.monotonic()
                rec,stats=trial(h,a,i,v,d,j,world,pack,expected,phase=="restart")
                assert stats["matched"] or rec["controls"]["own"]["grade"]["failure"]!="right"
                records.append(rec)
                measures.append(stats)
                print(phase,v,d,j,round(time.monotonic()-t,2),stats["matched"],stats["net"],flush=True)
    doc=finish(cfg,records,measures)
    out=p/(phase+".json" if phase!="all" else "result.json")
    if phase=="restart":
        assert doc==read(p/"pilot.json")
        doc=base.proof(p,cfg,records)
    if not out.exists():
        store(out,doc)
    assert read(out)==doc
    print(a,i,phase,doc.get("totals",doc),doc.get("comparison",{}),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h",type=Path)
    ap.add_argument("a",choices=PARENTS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("phase",choices=task.STAGES)
    run(**vars(ap.parse_args()))
