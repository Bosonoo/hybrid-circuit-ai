"""VERSO. Practice on simulated lines with the actual word pins, then read rendered pairs."""
from pathlib import Path
import time
import sys
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verso_cases as ex
import recto_run as base
import recto_cases as task
import inset_fit as old
from insetr_fit import prepare_rows
from inset_cell import sheets,ascii_light
from recto_run import PARENTS,COURSES,source,digest,signature,read,store,N

CODES=("verso_fit","verso_cases","inset_fit","insetr_fit","inset_cell","book_train")


def folder(h,a,i,k):
    return h/("v2verso"+k+a+str(i))


def config(h,a,i,k,get=read):
    q=base.folder(h,a,i,k)
    parent=source.folder(h,a,i,k)
    assert get(q/"restart.json")==base.proof(q,get(q/"result.json"))
    assert base.design(h,a,i,k,get)==get(q/"settings.json")
    ref=get(parent/"settings.json")
    net=old.make(i)
    return dict(arm=a,seed=i,course=k,parent=digest(q/"restart.json"),settings=digest(parent/"settings.json"),
       reader=ref["weights"],size=ref["count"],version=ex.lock(),lr=.003,steps=ex.STEPS,batch=ex.BATCH,
       clip=1.,beta1=.9,beta2=.98,l2=.002,initial=old.checksum(net),torch=str(torch.__version__),
       weights=old.count(net),code={key:digest(Path(__file__).with_name(key+".py")) for key in CODES})


def restore(path,cfg,arm):
    assert arm in ex.MODES and cfg==read(path/"settings.json")
    return old.restore(path,cfg,arm)


def world(h,a,i,k):
    return source.load(h,a,i,k,read(source.folder(h,a,i,k)/"settings.json"))


@torch.no_grad()
def screen(writer,lights,tiles,field):
    data=ex.challenge()
    out=[]
    for first in range(0,len(data),N):
        rows=data[first:first+N]
        pages=[x["page"] for x in rows]
        display=source.Display(lights,tiles,0,[pages,pages])
        sight=[display.read("own",j) for j in range(N)]
        eye=sheets([writer.pins.encode(line) for line in sight])
        bank=field.deposit(*eye)
        for what in task.ROLES:
            query=sheets([writer.pins.encode(ascii_light(u["questions"][what])) for u in rows]).x
            sample=field.attend(bank,query)
            raw=field.currents(sample)[0]
            for j,x in enumerate(rows):
                detail=task.examine(sample,x["page"],sight[j],j,x[what],x["name"],writer.pins,eye,raw)
                out.append(dict(j=x["j"],side=x["side"],what=what,**detail,
                        rendered=display.info["own",j]["exact"],source=signature(x)))
    return out


def compile_result(p,cfg,blocks,get=read):
    proof={"old":cfg["parent"]}
    tests={}
    for arm in ex.MODES:
        info=get(p/(arm+".json"))
        assert info["settings"]==signature(cfg) and info["arm"]==arm and info["replay"]
        assert info["stats"][-1]["step"]==ex.STEPS
        proof[arm]=digest(p/(arm+".json"))
    for kind in ("old",*ex.MODES):
        assert blocks[kind]["fit"]==proof[kind]
        tests[kind]=ex.diagnostic(blocks[kind]["data"])
    return dict(config=signature(cfg),panels=signature(blocks),paired=tests,parent=proof)


def run(h,a,i,k,restart=False):
    cfg=config(h,a,i,k)
    p=folder(h,a,i,k)
    p.mkdir(exist_ok=True)
    if not (p/"settings.json").exists():
        assert not restart
        store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    writer,light,tiles=world(h,a,i,k)
    if not restart:
        with torch.no_grad():
            tensors=prepare_rows(writer.pins,ex.practice())
        for arm in (ex.MODES if i%2 else ex.MODES[::-1]):
            if not (p/(arm+".json")).exists():
                old.fit(p,cfg,tensors,arm)
    blocks={}
    for arm in ("old",*ex.MODES):
        if arm=="old":
            # Return.read is the underlying Inset.attend without the handback.
            field=writer.field.read.__self__
            fit=cfg["parent"]
        else:
            field=restore(p,cfg,arm)
            fit=digest(p/(arm+".json"))
        file=p/(arm+"_pairs.json")
        rows=dict(fit=fit,data=screen(writer,light,tiles,field))
        if not restart and not file.exists():
            store(file,rows)
        assert rows==read(file)
        blocks[arm]=rows
    packet=compile_result(p,cfg,blocks)
    if not restart and not (p/"result.json").exists():
        store(p/"result.json",packet)
    assert packet==read(p/"result.json")
    if restart:
        summary=dict(result=digest(p/"result.json"),pairs=packet["panels"],n=576)
        if not (p/"restart.json").exists():
            store(p/"restart.json",summary)
        assert summary==read(p/"restart.json")
    print(a,i,k,restart,packet["paired"],flush=True)


def args():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h",type=Path)
    ap.add_argument("a",choices=PARENTS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("k",choices=COURSES)
    ap.add_argument("--restart",action="store_true")
    return vars(ap.parse_args())


if __name__=="__main__":
    run(**args())
