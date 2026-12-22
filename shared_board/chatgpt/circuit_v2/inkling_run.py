"""INKLING. Change only a live writer's inspection contact. Simulated input only."""
from collections import defaultdict
from pathlib import Path
import argparse
import time
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkling_cell as c
import doubtpage_run as probe
import flyleaf_run as old
from doubtpage_run import (desk,base,task,read,store,signature,digest,PARENTS)
from bookend_run import (play,save,replay_existing,replay_scene,fingerprint,
                           checkpoint,restore_state)
from flyleaf_measure import CORE,EVENTS,total,outcome
FILES=tuple(dict.fromkeys(("inkling_cell","inkling_run",*probe.FILES,*old.FILES)))


def folder(h,a,i):
    return h/("v2inkling"+a+str(i))


def protocol():
    return signature([task.lock(),probe.lock(),c.SEED,c.NAMES,c.COST,c.ARMS,[3,1,2],.5])


def settings(h,a,i,get=read):
    p=probe.folder(h,a,i)
    b=old.folder(h,a,i)
    assert get(b/"restart.json")==old.proof(b,get(b/"result.json"))
    assert get(p/"settings.json")==probe.spec(h,a,i,get)
    assert get(p/"restart.json")==probe.proof(p,get(p/"result.json"))
    return dict(actor=a,seed=i,design=protocol(),desk=digest(p/"restart.json"),
         short=digest(b/"restart.json"),inputs=digest(b/"fit.json"),parameters=2,
         software=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def fitting(h,a,i,cfg,get=read):
    """Rebuild 336 earlier practice results before restricting supervision to names."""
    b=old.folder(h,a,i)
    original=get(b/"fit.json")
    src=old.base.folder(h,a,i)
    rails=old.cell.rc.alphabet()
    practice=[]
    for v in old.MODES:
        practice.extend(old.features(h,a,i,v,src,old.decoder(h),rails,get))
    assert signature(practice)==original["items"]
    weights=c.train(practice,i)
    return dict(config=signature(cfg),practice=signature(practice),names=96,weights=weights)


def short(h,a,i,w,get=read):
    b=old.folder(h,a,i)
    saved=get(b/"fit.json")
    results=get(b/"result.json")
    totals=[]
    rows=[]
    for v in old.FRESH:
        records,history=old.verify(h,a,i,v,saved["weights"],get)
        for r,check in zip(records,history,strict=True):
            choices=c.compare(w,r["match"],r["peak"],r["opposite"],check["look"])
            for key,take in choices.items():
                rows.append(outcome(r,key,float(take)))
    assert len(rows)==336*len(c.ARMS)
    for k in c.ARMS:
        for p,part in [*((e,(e,)) for e in EVENTS),("core",CORE),("all",EVENTS)]:
            stats=total([r for r in rows if r["mode"]==k and r["event"] in part])
            if k=="original":
                ref=next(r for r in results["totals"] if r["mode"]=="early" and r["panel"]==p)
                assert all(ref[k0]==n for k0,n in stats.items())
            totals.append(dict(mode=k,panel=p,**stats))
    return dict(totals=totals,proof=signature(rows)),rows


def reference(h,a,i,v,d,get=read):
    root=probe.folder(h,a,i)
    return get(root/(v+str(d)+".json"))["rows"]


def estimate(w,z):
    modes=z["modes"]
    return c.compare(w,modes["normal_self"]["match"],z["peak"],
                 modes["normal_other"]["match"],z["proposed"])


def measure(q,ref,w):
    actual=q["result"]
    projections=estimate(w,ref)
    take=projections["match"]
    assert q["planned"]==take
    assert actual["denied"]==ref["blocked"]
    return dict(**projections,used=int(take==actual["asks"]),
          possible=ref["inspect"] if take else ref["blocked"],
          correct=actual["ordinary"],no_view=ref["blocked"],inspect=ref["inspect"],
          possible_old=ref["correct"],old_seen=ref["seen"],peak=ref["peak"],
          match_level=ref["modes"]["normal_self"]["match"],
          other_level=ref["modes"]["normal_other"]["match"])


def trial(h,a,i,v,d,j,world,pack,ref,restart):
    cfg,actors,tiles,weights=world
    q=folder(h,a,i)
    stem=base.token(v,d,j)+".json"
    dest=q/stem
    if dest.is_file() and not restart:
        return replay_existing(dest,cfg)
    previous=desk.folder(h,a,i)
    path=previous/stem
    prior=replay_existing(path,read(previous/"settings.json"))
    book=read(path.with_suffix(".private"))
    z,books,pages,initial=pack
    assert (ref["panel"],ref["draw"],ref["j"])==(v,d,j)
    start=base.before(actors["own"],books[d][j],z,v,j,d,i)
    assert initial["initial"]==prior["source"] and fingerprint(start)==prior["memory"]
    row=task.page(v,j,d)
    stamp=""
    if j in task.PILOT:
        point=dest.with_suffix(".pt")
        if restart:
            assert point.exists()
        stamp=checkpoint(point,(start,(0.,0.)))
        if restart:
            start=restore_state(point)[0]
    inputs=dict(own=pages[d][j],deny=pages[d][j],blank="",other=pages[1-d][j])
    answers={}
    moves={}
    ran=[]
    # The pre-action diagnostic is read for verification *after* this policy runs.
    assert task.MODES[0]=="own"
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as earlier:
        for k in task.MODES:
            if j in task.PILOT or k=="own" or (k!="deny" and answers["own"]["receipt"]["first"]==3):
                who=actors["deny" if k=="deny" else "own"]
                tape,item=play(who,tiles,row,start,inputs[k])
                ran.append(k)
            elif k=="deny":
                tape,item=earlier[k],book[k]
                replay_scene(tiles,row,"read",None,inputs[k],tape,item["receipt"],item["text"])
            else:
                tape,item=moves["own"],answers["own"]
                replay_scene(tiles,row,"read",None,inputs[k],tape,item["receipt"],item["text"])
            if k=="deny":
                assert item==book[k] and np.array_equal(tape,earlier[k])
            moves[k]=tape
            answers[k]=item
        status=answers["own"]["receipt"]
        if status["first"]!=3:
            assert np.array_equal(moves["own"],moves["deny"])
    lights=status["levels"]
    match=ref["modes"]["normal_self"]["match"]
    slope,bias=weights["match"]
    level=slope*match+bias
    planned=int(level>0)
    assert abs(lights[3]-level)<=probe.TOL and abs(lights[7]-match)<=probe.TOL
    assert lights[9]==ref["steps"] and lights[10]==planned
    assert status["visible"]==book["own"]["receipt"]["visible"]
    for k in ("blank","other"):
        s=answers[k]["receipt"]
        assert all(status[key]==s[key] for key in ("visible","appeared","first","levels"))
        n=s["appeared"] if s["appeared"]>=0 else s["ticks"]
        assert np.array_equal(moves["own"][:n],moves[k][:n])
    controls,summary=base.evidence(v,d,j,books,answers)
    record=dict(config=signature(cfg),panel=v,draw=d,j=j,route=signature(row),
        saved=stamp,source=prior["source"],memory=fingerprint(start),previous=digest(path),
        observation=signature(ref),controls=controls,result=summary,ran=ran,
        planned=planned,steps=ref["steps"],drive=level)
    save(dest,record,moves,answers)
    return replay_existing(dest,cfg)


def finish(cfg,records,details,short_doc):
    result=base.finish(cfg,records)
    assert len(records)==len(details)
    by=[]
    for arm in c.ARMS:
        ticks=sum(r[arm] for r in details)
        repairs=sum(t[arm]*t["inspect"]*(1-t["no_view"]) for t in details)
        lost=sum(t[arm]*(1-t["inspect"])*t["no_view"] for t in details)
        hits=sum(r["no_view"] for r in details)+repairs-lost
        by.append(dict(mode=arm,n=len(records),asks=ticks,hits=hits,
                   gain=repairs,harm=lost,utility10=10*hits-ticks))
    scores={r["mode"]:r["utility10"] for r in by}
    t=result["totals"]
    assert t["n"]==len(records)
    fee=10*t["ordinary"]-sum(r["planned"] for r in records)
    diff=sum(z["possible"]!=z["correct"] for z in details)
    random=scores["never"]+(scores["always"]-scores["never"])*t["asks"]/len(records)
    basic=fee-max(scores["never"],scores["always"],random)
    targeted=fee-max(scores[k] for k in ("original","peak","shuffle"))
    qualified=int(t["n"]==48 and result["eligible"] and t["strict"]>=1 and basic>=30 and targeted>=10)
    short={(r["mode"],r["panel"]):r for r in short_doc["totals"]}
    damage=short["match","change"]["stale"]
    delta=short["match","core"]["correct"]-short["original","core"]["correct"]
    safe=int(damage==0 and delta>=-2)
    policy=dict(utility10=fee,random10=random,advantage10=basic,control10=targeted,
       not_delivered=diff,short_difference=delta,short_stale=damage,price_ok=qualified,
       wider_ok=safe,passed=int(qualified and safe),
       calls=sum(r["controls"]["own"]["steps"] for r in records),
       visits=sum(len(r["ran"]) for r in records))
    return dict(**result,details=signature(details),alternate=by,evaluation=policy)


def put(path,data):
    if not path.exists():
        store(path,data)
    assert read(path)==data


@torch.inference_mode()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    cfg=settings(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    put(p/"settings.json",cfg)
    learned=fitting(h,a,i,cfg)
    put(p/"fit.json",learned)
    w=learned["weights"]
    short_doc,_=short(h,a,i,w)
    put(p/"short.json",short_doc)
    print(a,i,phase,"practice",learned["names"],"short",short_doc["proof"],flush=True)
    if phase=="fit":
        return
    earlier,actors,tiles=base.construct(h,a,i)
    assert signature(earlier)==read(desk.folder(h,a,i)/"settings.json")["setup"]
    assert actors["own"].desk is not actors["deny"].desk
    assert actors["own"].net.writer is actors["deny"].net.writer
    # The denied contact retains the original driver for numerical replay.
    actors["own"].desk.current=c.install(w)
    desk.wiring.restrict(actors["own"].net.writer.field)
    world=cfg,actors,tiles,w
    records=[]
    info=[]
    for v in task.PANEL:
        for d in task.ROWS:
            pack=base.sources(h,a,i,v,d)
            refs=reference(h,a,i,v,d)
            for j in (task.COHORT if phase=="all" else task.PILOT):
                now=time.monotonic()
                r=trial(h,a,i,v,d,j,world,pack,refs[j],phase=="restart")
                sub=measure(r,refs[j],w)
                records.append(r)
                info.append(sub)
                print(phase,v,d,j,round(time.monotonic()-now,2),
                  r["planned"],r["result"]["ordinary"],r["result"]["strict"],flush=True)
    result=finish(cfg,records,info,short_doc)
    dest=p/("result.json" if phase=="all" else "pilot.json")
    if phase=="restart":
        assert read(dest)==result
        put(p/"restart.json",base.proof(p,cfg,records))
    else:
        put(dest,result)
    print(a,i,phase,result["totals"],result["evaluation"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h",type=Path)
    ap.add_argument("a",choices=PARENTS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("phase",choices=("fit",*task.STAGES))
    run(**vars(ap.parse_args()))
