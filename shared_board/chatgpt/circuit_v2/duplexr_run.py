"""DUPLEXR. Matched reruns after altering statement and/or question diversity."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duplex_run as r
import duplexr_cases as c
from duplex_run import read,put,signature,digest,cell,book

LOCK="8880034dca895bcc69416b748df3564f72c680cf72b447d2f8a985e7b3bab48e"
CODE=("duplexr_cases","duplexr_run")
TAGS=dict(questions="signed",statements="signed",joint="signed",plain="plain",sham="scramble")


def folder(h,a,i,kind):
    return h/("v2duplexr"+kind+a+str(i))


def code():
    return {n:digest(Path(__file__).with_name(n+".py")) for n in CODE}


def config(base):
    assert c.check()==LOCK
    visits=dict(base=c.count(c.c.build("practice")))
    visits.update({k:c.count(c.build(k)) for k in c.FITS})
    return dict(**base,base=signature(base),revision=LOCK,changed=code(),tokens_per_course=visits)


def score(items):
    # Preserve the original denominators. The extra branches are independent fits.
    renamed={"signed":"joint","scramble":"sham"}
    summary=r.summarize({k:items[renamed.get(k,k)] for k in ("signed","plain","scramble","cross","off")})
    for k in ("base","questions","statements"):
        temp=r.summarize({m:items[k] for m in ("signed","plain","scramble","cross")})
        summary["score"][k]=temp["score"]["signed"]
    summary["score"]["joint"]=summary["score"].pop("signed")
    summary["score"]["sham"]=summary["score"].pop("scramble")
    return summary


def panel(items,key):
    summary=score(items)
    count=summary["score"]["joint"]["both"]
    improvement=count-summary["score"]["base"]["both"]
    return dict(**summary,gain=improvement,qualified=int(summary["gate"] and count>=(36 if key=="regular" else 24)
                                               and (key!="blind" or improvement>=12)))


def examine(p,cfg,pins,parent,old,restart):
    models={k:r.restored(p/k,cfg,TAGS[k]) for k in c.FITS}
    models["base"]=r.restored(parent,old,"signed")
    checks={}
    for k in c.PANELS:
        dataset=r.prepare(pins,c.build(k))
        tables={arm:r.results(models[arm],dataset,TAGS.get(arm,"signed")) for arm in models}
        for mode in ("off","cross"):
            tables[mode]=r.results(models["joint"],dataset,mode)
        if k!="blind":
            assert tables["base"]==read(parent/(k+"_items.json"))["modes"]["signed"]
        path=p/(k+"_items.json")
        put(path,dict(lock=LOCK,config=signature(cfg),panel=k,modes=tables),restart)
        checks[k]=panel(tables,k)
        print(k,[checks[k]["score"][arm]["both"] for arm in c.ARMS],checks[k]["eligible"],
              checks[k]["transferred"],flush=True)
    return dict(settings=signature(cfg),scores=checks,
          passed=int(all(checks[k]["qualified"] for k in ("regular","wording","frame","both","blind"))),
          fits={m:digest(p/m/(TAGS[m]+".json")) for m in c.FITS},
          evaluations={k:digest(p/(k+"_items.json")) for k in c.PANELS})


def run(h,a,i,kind,restart):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parent=r.folder(h,a,i,kind)
    assert read(parent/"restart.json")==dict(result=digest(parent/"result.json"),verified=1)
    reader,port,src=book.inherited(h,a,i,"open")
    pins=cell.Pins(reader.net.embedding.weight,port)
    del reader
    old=r.config(a,i,kind,src)
    assert read(parent/"settings.json")==old
    cfg=config(old)
    p=folder(h,a,i,kind)
    p.mkdir(exist_ok=True)
    put(p/"settings.json",cfg,restart)
    if not restart:
        data=None
        previous=None
        for mode in c.FITS if i%2 else c.FITS[::-1]:
            tag=TAGS[mode]
            dest=p/mode
            dest.mkdir(exist_ok=True)
            if not (dest/(tag+".json")).exists():
                use=c.build(mode)
                if previous!=use:
                    data=r.prepare(pins,use)
                previous=use
                record=r.train(dest,cfg,tag,data)
                print(mode,record["seconds"],record["samples"][-1]["loss"],flush=True)
        del data
    res=examine(p,cfg,pins,parent,old,restart)
    done=put(p/"result.json",res,restart)
    if restart:
        put(p/"restart.json",dict(result=done,verified=1))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],"--restart" in sys.argv)
