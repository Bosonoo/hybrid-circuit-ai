"""RELEVANCE. Apply the learned menu currents to a visible simulated desk."""
import argparse
from pathlib import Path
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from relevance_fit import load_actor,LOCK,MODELS,VARIANTS,read,save,digest,sig
from relevance_cell import transfer,CHARGES
from relevance_cases import EXAMS,SIZE
from coda_run import old_control,branch,filename,MOTION,EDITOR,QUIET
from lookback_run import (segment,record,checkpoint,restore_state,replay,fingerprint,first,
                          confidence,THRESHOLD,LIMIT,split,wrap,trace)
from lookback_scores import quiet
from consult_run import timing,history

BRANCHES=("side","revision","normal","erased")


def inputs(base,trained,variant):
    return dict(arm=base["arm"],seed=base["seed"],variant=variant,study=LOCK,cfg=sig(base),
            net=sig(trained),motion=MOTION,editor=EDITOR,quiet=QUIET,threshold=THRESHOLD,
            span=LIMIT,charges=CHARGES,code={k:digest(Path(__file__).with_name(k+".py")) for k in
            ("relevance_run","relevance_fit","relevance_cell","coda_run","lookback_run",
             "lookback_scores","consult_run","notepad_desk","notepad_run","bookplate_run",
             "afterimage_cell")})


def erase(x):
    page,xy=x
    parent,m=split(page.language[:-1])
    h=wrap(parent,m._replace(bank=torch.zeros_like(m.bank)))+page.language[-1:]
    return page._replace(language=h),xy


def start(p,actor,bank,r,cfg):
    j=r["index"]
    stem="open%02d"%j
    file=p/(stem+".json")
    if not file.is_file():
        steps={}
        t=time.monotonic()
        at,text=history(steps,actor,bank,r)
        saved=checkpoint(filename(p,j),at) if at else ""
        save(file,dict(**record(p,stem,steps),settings=sig(cfg),j=j,saved=saved,paper=sig(text),
                    seconds=time.monotonic()-t))
    x=read(file)
    assert x["settings"]==sig(cfg) and x["j"]==j
    assert x["answers"]==digest(p/(stem+".private")) and x["actions"]==digest(p/(stem+".npz"))
    transcript=read(p/(stem+".private"))
    doc=""
    for k in ("intro","write"):
        row=x["entries"].get(k,{})
        if row.get("opened")==0 and row["submitted"]:
            doc=transcript[k]
    assert x["paper"]==sig(doc)
    if not x["saved"]:
        return None,doc,digest(file)
    assert digest(filename(p,j))==x["saved"]
    at=restore_state(filename(p,j))
    assert fingerprint(at[0])==x["entries"]["write"]["review"]
    return at,doc,digest(file)


def prepare(steps,actor,bank,r,at,doc):
    result={}
    if at is None:
        return result
    result["normal"]=at
    result["erased"]=erase(at)
    branch(steps,actor,bank,r,"quiet","quiet",r["stop"],at,doc)
    for k in BRANCHES[:2]:
        key=k+"_notice"
        state,_=branch(steps,actor,bank,r,key,"edit",r[k],at,doc)
        if state is not None and quiet(steps[key][0]):
            result[k]=state
    return result


def evaluate(actor,bank,case,at,doc,twin,other,target):
    q=first(actor,bank,case,replay(at),doc,"check")
    z=first(actor,bank,case,replay(at),twin,"check")
    assert torch.equal(q.light,z.light) and fingerprint(q.page)==fingerprint(z.page)
    report=dict(choice=q.first,route=q.light.tolist(),swap=-1)
    if q.first<0:
        return report
    if other:
        # This intervention can exchange only the new source trace.
        alt=transfer(at,other)
        u=first(actor,bank,case,alt,doc,"check")
        report.update(swap=u.first,alt=u.light.tolist())
        keep=q.page._replace(language=q.page.language[:-1])
        rev=u.page._replace(language=u.page.language[:-1])
        assert fingerprint(keep)==fingerprint(rev)
        if not actor.net.context.gain:
            assert torch.equal(q.light,u.light)
        sham=first(actor,bank,case,transfer(at,at),doc,"check")
        assert torch.equal(q.light,sham.light) and fingerprint(q.page)==fingerprint(sham.page)
    return dict(report,direct=confidence(actor,q.page.language,target))


def travel(steps,actor,bank,r,states,page,other):
    info={}
    case=dict(r,check=r["later"])
    for k in BRANCHES:
        if k not in states:
            continue
        a=states[k]
        before=fingerprint(a[0])
        objective=r["fresh"] if k=="revision" else r["origin"]
        b=states.get({"side":"revision","revision":"side"}.get(k))
        timing(steps,k,actor,bank,case,a,page,other)
        extra=evaluate(actor,bank,case,a,page,other,b,objective)
        item,moves,_=steps[k]
        assert item["before"]==before and item["first"]==extra["choice"]
        assert item["initial"]==extra["route"] and fingerprint(a[0])==before
        if item["page_calls"]:
            n=item["appeared"]
            assert n>=0
            for suffix in ("_twin","_empty"):
                row,wave,_=steps[k+suffix]
                assert row["appeared"]==n and row["visible"]==item["visible"]
                assert np.array_equal(wave[:n],moves[:n])
            extra["motion"]=trace(moves[:n])
        info[k]=extra
    return info


def visit(p,actor,bank,cfg,rows,j):
    r=rows[j]
    path=p/("turn%02d.json"%j)
    at,doc,old=start(p,actor,bank,r,cfg)
    _,other,peer=start(p,actor,bank,rows[j^1],cfg)
    if not path.exists():
        t=time.monotonic()
        steps={}
        forks=prepare(steps,actor,bank,r,at,doc)
        probe=travel(steps,actor,bank,r,forks,doc,other)
        save(path,dict(settings=sig(cfg),j=j,original=old,other=peer,probe=probe,
                **record(p,path.stem,steps),seconds=time.monotonic()-t))
    x=read(path)
    assert x["settings"]==sig(cfg) and x["original"]==old and x["other"]==peer and x["j"]==j
    return digest(path)


def verify(p,actor,bank,cfg,r):
    j=r["index"]
    path=p/("turn%02d.json"%j)
    x=read(path)
    at,doc,key=start(p,actor,bank,r,cfg)
    assert x["settings"]==sig(cfg) and x["original"]==key
    assert x["answers"]==digest(path.with_suffix(".private")) and x["actions"]==digest(path.with_suffix(".npz"))
    text=read(path.with_suffix(".private"))
    steps={}
    forks=prepare(steps,actor,bank,r,at,doc)
    # Repeat both announcements then answer the unrelated and actual
    # changes from the checkpoint in a separately launched process.
    for k in BRANCHES[:2]:
        if k in forks:
            branch(steps,actor,bank,r,k,"check",r["later"],forks[k],doc)
    assert set(steps)==set(x["entries"])&{"quiet","side_notice","revision_notice","side","revision"}
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as npz:
        for k,(event,actions,actual) in steps.items():
            assert text[k]==actual and event==x["entries"][k] and np.array_equal(npz[k],actions)
    return dict(loaded=int(bool(at)),answers=sum(k in steps for k in BRANCHES[:2]),
             ticks=sum(len(a) for _,a,_ in steps.values()),source=digest(path))


@torch.no_grad()
def run(h,arm,i,v,restart):
    home,actor,bank,base,trained,exam,prior=load_actor(h,arm,i,v)
    out=home/"desk"
    out.mkdir(exist_ok=True)
    cfg=inputs(base,trained,v)
    save(out/"settings.json",cfg)
    proofs={}
    if restart:
        active=read(out/"result.json")
        assert active["settings"]==sig(cfg)
        for stage,rows in exam.items():
            for j,r in enumerate(rows):
                k=stage+str(j)
                proofs[k]=verify(out/stage,actor,bank,cfg,r)
                assert proofs[k]["source"]==active["proofs"][k]
        save(out/"restart.json",dict(settings=sig(cfg),proofs=proofs,result=digest(out/"result.json")))
        print(arm,i,v,"restart",len(proofs),sum(r["answers"] for r in proofs.values()),flush=True)
        return
    for stage,rows in exam.items():
        p=out/stage
        p.mkdir(exist_ok=True)
        for row in rows:
            start(p,actor,bank,row,cfg)
        for j in range(SIZE):
            proofs[stage+str(j)]=visit(p,actor,bank,cfg,rows,j)
            if (j+1)%6==0:
                print(arm,i,v,stage,j+1,flush=True)
    p=out/"earlier"
    p.mkdir(exist_ok=True)
    for j,r in enumerate(prior):
        proofs["old"+str(j)]=old_control(p,actor,bank,cfg,r)
    save(out/"result.json",dict(settings=sig(cfg),proofs=proofs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("variant",choices=VARIANTS)
    cli.add_argument("--restart",action="store_true")
    a=cli.parse_args()
    run(a.root,a.arm,a.seed,a.variant,a.restart)
