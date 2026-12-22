"""BOOKEND. Test if a real simulated move can bring the author back to a name."""
from pathlib import Path
import sys
import argparse
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookend_cases as task
import flydesk_run as hand
from flydesk_run import (body,digest,signature,read,store,original,previous,control,sight,
             perform,replay_scene,checkpoint,restore_state,fingerprint,initialize,save,replay_existing)
import verso_run as born
from verso_run import c,source,fit,PARENTS

CODE=tuple(dict.fromkeys(("bookend_cases","bookend_run","recto_run","recto_cases",
      "verso_run","verso_fit","verso_cases",*hand.CODE)))


def folder(h,a,i):
    return h/("v2bookend"+a+str(i))


class Neutral:
    def drive(self,ids):
        return -1.


def settings(h,a,i,get=read):
    earlier=born.folder(h,a,i,"open")
    access=source.access.folder(h,a,i)
    desk=control.folder(h,a,i)
    assert get(earlier/"restart.json")["source"]==digest(earlier/"result.json")
    assert get(earlier/"settings.json")==born.config(h,a,i,"open",get)
    assert get(access/"restart.json")==source.access.proof(access,get(access/"result.json"))
    assert get(desk/"settings.json")["pins"]
    return dict(actor=a,seed=i,course="open",protocol=task.lock(),
                author=digest(earlier/"restart.json"),choice=digest(access/"fit.json"),
                route=digest(desk/"settings.json"),previous=digest(previous.folder(h,a,i)/"fit.json"),
                bank=body.TOTAL,age=sight.MAXAGE,clock=sight.CURRENTS,
                gain=body.GAIN,threshold=body.THRESHOLD,dropped=True,
                engine=str(torch.__version__),files={j:digest(Path(__file__).with_name(j+".py")) for j in CODE})


def construct(h,a,i):
    cfg=settings(h,a,i)
    writer,light,tiles=fit.world(h,a,i,"open")
    p=fit.folder(h,a,i,"open")
    writer.field=born.Return(fit.restore(p,read(p/"settings.json"),"real"))
    contact,correct,active=control.train(writer.port,task.practice())
    old=read(control.folder(h,a,i)/"settings.json")
    assert old["pins"]==hand.digest_array(contact.numpy())
    coeff=read(previous.folder(h,a,i)/"fit.json")["weights"]["learned"]
    decision=read(source.access.folder(h,a,i)/"fit.json")["weights"]["early"]
    assert len(decision)==16
    # With no intervening edit, the original FLYLEAF operation has no stale gate.
    idle=dict(mode="ordered",keys=[8],active=[[0.]*17],bias=-1.)
    actors={}
    for mode in ("own","deny"):
        kind="gru" if a=="bareequalres" else "rc"
        main=body.Desk(h,i,kind,writer,contact,coeff,old["blank_slope"],decision,idle,mode)
        main.stale=Neutral()
        assert main.proof==old["hand"] and np.array_equal(main.w,light)
        actors[mode]=hand.Hand(main)
    cfg.update(practice=len(task.practice()),correct=correct,confident=active,route_weight=old["pins"],
          hand=signature(old["hand"]),reader=read(p/"real.json")["weights"],added=contact.numel())
    return cfg,actors,tiles


def branch(state,j):
    def pull(z):
        assert isinstance(z,torch.Tensor) and len(z)==source.N
        return z[j:j+1].contiguous().clone()
    return tuple(tuple(pull(x) for x in layer) for layer in state)


def before(actor,books,z,v,j,d,seed):
    author=actor.net.writer
    initial=branch(z[1],j)
    record=body.begin()
    for key in ("opening","story"):
        if key in books:
            printed=author.decode(books[key]["ids"])
            assert printed==books[key]["text"]
            record=body.letters(record,actor.net.ions,printed+" ")
    # This prior document was saved in the simulator by the examiner.
    # The file-present level is a condition of every trial, including blank.
    record[1]=1.
    saved=author.start(initial)+((record,),)
    page=actor.birth()._replace(language=saved,
          rng=initialize(task.SEED+seed*3191+task.PANEL.index(v)*193+31*j+7*d))
    return page


def sources(h,a,i,v,d):
    block,z,books,pages,_=born.sources(h,a,i,"open",v,d)
    # The following reconstruction is for checking the independently
    # emitted trace. It is never an alternative route to the document.
    return z,books,pages,block["name"]


def play(actor,tiles,episode,initial,text):
    ident=fingerprint(initial)
    after,document,said,tape,receipt=perform(actor,tiles,episode,"read",(initial,None),text)
    assert fingerprint(initial)==ident==receipt["before"]
    cursor,check=replay_scene(tiles,episode,"read",None,text,tape,receipt,said)
    assert document==check and (not after or after[1]==cursor)
    return tape,dict(text=said,receipt=receipt)


def evidence(v,d,j,docs,material):
    names=[c.named(v,c.cases(v)[j],seq[j]) for seq in docs]
    who,twin=names[d],names[1-d]
    choices={}
    for m in task.MODES:
        row=material[m]
        status=row["receipt"]
        grade=task.grade(who,twin,row["text"],status)
        choices[m]=dict(grade=grade,output=status["output"],steps=status["ticks"],
                         movement=status["moved"],state=status["review"])
    return choices,task.outcome(choices,bool(who and twin and who!=twin))


def token(v,d,j):
    return v+str(j)+"_"+str(d)


def run_one(h,a,i,v,d,j,world,pack,restart=False):
    cfg,actors,tiles=world
    p=folder(h,a,i)
    key=token(v,d,j)
    target=p/(key+".json")
    if target.is_file() and not restart:
        return replay_existing(target,cfg)
    if restart:
        replay_existing(target,cfg)
    z,books,pages,reference=pack
    row=task.page(v,j,d)
    start=before(actors["own"],books[d][j],z,v,j,d,i)
    assert source.src.key(z)==reference["initial"]
    if j in task.PILOT:
        dest=p/(key+".pt")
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
    for m in task.MODES:
        policy=actors["deny" if m=="deny" else "own"]
        motions,doc=play(policy,tiles,row,start,inputs[m])
        actions[m]=motions
        answers[m]=doc
    actual=answers["own"]["receipt"]
    for m in ("blank","other"):
        r=answers[m]["receipt"]
        assert r["visible"]==actual["visible"] and actual["first"]==r["first"]
        cut=r["appeared"] if r["appeared"]>=0 else r["ticks"]
        assert actual["appeared"]==r["appeared"] and np.array_equal(actions[m][:cut],actions["own"][:cut])
    controls,summary=evidence(v,d,j,books,answers)
    record=dict(config=signature(cfg),panel=v,draw=d,j=j,route=signature(row),saved=stamp,
        source=reference["initial"],memory=fingerprint(start),letters=len(inputs["own"]),
        previous=reference["contacts"][j]["access"],controls=controls,result=summary)
    save(target,record,actions,answers)
    return replay_existing(target,cfg)


def finish(cfg,records):
    rows=task.counts(records)
    return dict(input=signature(cfg),pairs=signature(records),totals=rows,eligible=task.passline(rows))


def proof(p,cfg,records):
    return dict(file=digest(p/"result.json"),setup=signature(cfg),cases=signature(records),
            replies=len(records)*len(task.MODES))


@torch.inference_mode()
def run(h,a,i,phase):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    world=construct(h,a,i)
    cfg=world[0]
    if not (p/"settings.json").exists():
        assert phase=="pilot"
        store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    records=[]
    for v in task.PANEL:
        for d in task.ROWS:
            pack=sources(h,a,i,v,d)
            trace=source.traces(world[1]["own"].net.writer,source.relay.rc.alphabet(),pack[1])[d][0]
            for j in (task.COHORT if phase=="all" else task.PILOT):
                actor=world[1]["own"]
                page=before(actor,pack[1][d][j],pack[0],v,j,d,i)
                assert np.array_equal(trace[j],page.language[-1][0][body.BANK].numpy())
                start=time.monotonic()
                rec=run_one(h,a,i,v,d,j,world,pack,phase=="restart")
                records.append(rec)
                print(phase,v,d,j,round(time.monotonic()-start,1),rec["result"],flush=True)
    f=p/(phase+".json")
    if phase=="restart":
        assert read(p/"pilot.json")==finish(cfg,records)
        result=proof(p,cfg,records)
    else:
        result=finish(cfg,records)
        f=p/("pilot.json" if phase=="pilot" else "result.json")
    if not f.exists():
        store(f,result)
    assert result==read(f)
    print(a,i,phase,result.get("totals",result),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h",type=Path)
    ap.add_argument("a",choices=PARENTS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("phase",choices=task.STAGES)
    run(**vars(ap.parse_args()))
