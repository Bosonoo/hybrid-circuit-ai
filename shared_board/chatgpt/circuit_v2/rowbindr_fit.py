"""ROWBINDR. Identical page, role and order. Change which words surround the request."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rowbindr_cases as t
import rowbind_fit as old
from rowbind_fit import (read,store,signature,digest,former,orig,cell,restore,
                            fit,schedule,PARENTS,prepare_rows)
from bookrack_fit import args


def folder(h,a,i):
    return h/("v2rowbindr"+a+str(i))


def config(h,a,i,get=read):
    base=old.folder(h,a,i)
    cfg=old.config(h,a,i,get)
    assert cfg==get(base/"settings.json")
    previous=get(base/"result.json")
    assert get(base/"restart.json")==old.repeat(base,previous)
    return dict(cfg,prior_role=digest(base/"restart.json"),reframe=t.lock(),
         last={k:digest(Path(__file__).with_name(k+".py")) for k in ("rowbindr_cases","rowbindr_fit")})


def origin(h,a,i,k):
    if k=="reference":
        return former.folder(h,a,i,"open"),"real"
    if k=="former":
        return old.folder(h,a,i),"target"
    return folder(h,a,i),k


def completed(h,a,i,cfg,blocks,summary,get=read):
    base=old.folder(h,a,i)
    assert summary==dict(get(base/"lessons.json"),config=signature(cfg))
    linked={}
    for m in t.ARMS:
        src,name=origin(h,a,i,m)
        path=src/(name+".json")
        rec=get(path)
        assert rec["arm"]==name and rec["settings"]==signature(get(src/"settings.json"))
        for label,end in (("early","0100"),("checkpoint","0768")):
            assert digest(src/(name+end+".pt"))==rec[label]
        linked[m]=digest(path)
    marks={key:{} for key in t.STUDY}
    for (m,u),packet in blocks.items():
        assert packet["fit"]==linked[m]
        if u in t.old.STUDY and m in t.ARMS[:2]:
            k="reference" if m=="reference" else "target"
            assert packet==get(base/(k+"_"+u+".json"))
        marks[u][m]=t.v.diagnostic(packet["data"])
    return dict(fits=linked,panels=marks,grades=t.verdict(marks),settings=signature(cfg),
            scores=signature([blocks[k,u] for k in t.ARMS for u in t.STUDY]),data=signature(summary))


def repeat(q,record):
    return dict(source=digest(q/"result.json"),n=3840,cases=record["scores"],
                passed=int(all(z["passed"] for z in record["grades"])))


def run(h,a,i,restart):
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    ref=old.folder(h,a,i)
    if not restart and not (p/"settings.json").exists():
        store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    writer,light,tiles=orig.world(h,a,i,"open")
    with torch.no_grad():
        data=prepare_rows(writer.pins,t.practice())
        targets=cell.fields(data[1],data[3],i)
    active,sham=targets
    summary=dict(config=signature(cfg),count=len(active),present=int(active.any(1).sum()),
        true_slots=int(active.sum()),overlap=int((active&sham).sum()),
        labels=signature(active.int().tolist()),rotated=signature(sham.int().tolist()),
        exposure=signature(schedule(i)))
    assert summary==dict(read(ref/"lessons.json"),config=signature(cfg))
    target=p/"lessons.json"
    if not restart and not target.exists():
        store(target,summary)
    assert read(target)==summary
    if not restart:
        work=list(zip(t.ARMS[2:],targets,strict=True))
        for arm,index in (work if i%2 else work[::-1]):
            if not (p/(arm+".json")).is_file():
                fit(p,cfg,data+(index,),arm)
    suites=t.suites()
    blocks={}
    for mode in t.ARMS:
        src,name=origin(h,a,i,mode)
        field=restore(src,read(src/"settings.json"),name)
        for suite,records in suites.items():
            out=former.screen(writer,light,tiles,field,records)
            entry=dict(fit=digest(src/(name+".json")),data=out)
            path=p/(mode+"_"+suite+".json")
            if not restart and not path.exists():
                store(path,entry)
            assert read(path)==entry
            blocks[mode,suite]=entry
    record=completed(h,a,i,cfg,blocks,summary)
    if not restart and not (p/"result.json").exists():
        store(p/"result.json",record)
    assert read(p/"result.json")==record
    if restart:
        stable=repeat(p,record)
        if not (p/"restart.json").exists():
            store(p/"restart.json",stable)
        assert read(p/"restart.json")==stable
    print(a,i,restart,record["grades"],flush=True)


if __name__=="__main__":
    run(**args())
