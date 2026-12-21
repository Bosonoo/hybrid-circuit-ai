"""PINMAP. Hold practice, values and supervision fixed across all contact controls."""
import sys
from pathlib import Path
import torch
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
import insetr_fit as old
from insetr_fit import (Pins,prepared,read,config as check,
      prepare_rows,BODIES,save,seals,signature,digest)
from insetr_screen import screen
from inset_fit import fit,check_load,restore
from pinmap_cases import frozen,FRESH,NEW,KINDS,PANELS
from pinmap_change import change,transported,compare
from pinmap_measure import contrasts,results

LOCK="adcdbeca9f86748cbac6074d3acce54e2d122b1d689d4b1b68136e054ed98ede"


def folder(h,a,i):
    return h/("v2pinmap"+a+str(i))


def settings(h,a,i,source,locked):
    assert signature(locked)==LOCK
    p=old.folder(h,a,i)
    q=read(p/"settings.json")
    assert q==check(h,a,i,source,seals())
    link=read(p/"result.json")
    for k in ("mixed","exchanged"):
        assert link["records"][k]==digest(p/(k+".json"))
    previous=read(p/"mixed"/"settings.json")
    assert previous["course"]==locked["course"]
    return dict(arm=a,seed=i,prior=digest(p/"result.json"),locked=LOCK,
              case=signature(locked),origin=source["sha256"],training=signature(previous),
              engine=str(torch.__version__),count=q["weights"],total=q["total"],live=q["value"],
              code={name:digest(Path(__file__).with_name(name+".py")) for name in
              ("pinmap_run","pinmap_cases","pinmap_change","pinmap_measure",
              "insetr_fit","insetr_screen","inset_cell","inset_fit")})


def checked(p,mode,key):
    x=read(p/"mixed"/"settings.json")
    if mode=="native":
        return x
    return dict(x,style=mode,control=signature(key))


def tested(net,pin,port,panels):
    report={}
    for label,group in panels.items():
        pri=FRESH if label=="prior" else NEW
        fixed=screen(net,pin,port,group)
        sweep={}
        for k in range(4):
            cases=[dict(row,goals={tag:strings[k] for tag,strings in pri.items()}) for row in group]
            sweep[str(k)]=screen(net,pin,port,cases,("name","ordinary"))
        report[label]=dict(assigned=fixed,cross=sweep)
    return report


def reference(z,p):
    v=read(p/"mixed.json")["data"]
    assert z["assigned"]==v["later"]
    assert z["cross"]==v["crossed"]


def table(h,a,i,kind,data,panels,weight,pin,cfg,verify):
    root=folder(h,a,i)
    prev=old.folder(h,a,i)
    config=checked(prev,kind,cfg)
    view=change(pin,weight,kind)
    control=digest_map(view.words)
    path=prev/"mixed" if kind=="native" else root/kind
    if kind!="native" and not verify:
        path.mkdir(exist_ok=True)
        save(path/"settings.json",config)
        if not (path/"real.json").is_file():
            fit(path,config,prepare_rows(view,data),"real")
    assert read(path/"settings.json")==config
    reader=restore(path,config,"real")
    marks=read(path/"real.json")
    assert marks["replay"] and marks["settings"]==signature(config)
    check_load(path/"real0100.pt",marks["early"],config,"real",100)
    filename=root/(kind+".json")
    if not filename.exists() or verify:
        exam=tested(reader,view,view.port,panels)
        largest=None
        if kind=="native":
            reference(exam["prior"],prev)
            rotated=change(pin,weight,"turn")
            mirrored=transported(reader)
            check=screen(mirrored,rotated,view.port,panels["prior"])
            largest=compare(exam["prior"]["assigned"],check)
        report=dict(mapping=control,proof=digest(path/"real.json"),learned=marks["weights"],
                    restored=largest,measures=exam,summary=list(contrasts(exam,panels)))
        if not verify:
            save(filename,report)
        assert read(filename)==report
    measured=read(filename)
    assert measured["mapping"]==control and measured["learned"]==marks["weights"]
    assert measured["proof"]==digest(path/"real.json")
    assert measured["summary"]==list(contrasts(measured["measures"],panels))
    print(a,i,kind,[(y["complete"],y["all_forms"],y["false_use"]) for y in measured["summary"]],flush=True)
    return measured["summary"],digest(filename)


def digest_map(data):
    from hashlib import sha256
    return sha256(data.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run(h,a,i,verify=False):
    data,panels,lock=frozen()
    actor,port,source=prepared(h,a,i,"fade")
    cfg=settings(h,a,i,source,lock)
    root=folder(h,a,i)
    if not verify:
        root.mkdir(exist_ok=True)
        save(root/"settings.json",cfg)
    assert read(root/"settings.json")==cfg
    weight=actor.net.embedding.weight
    pin=Pins(weight,port)
    brief={}
    marks={}
    order=KINDS if i%2 else ("native",*KINDS[:0:-1])
    for k in order:
        brief[k],marks[k]=table(h,a,i,k,data,panels,weight,pin,cfg,verify)
    summary=results(brief)
    final=dict(setup=signature(cfg),papers=marks,**summary)
    if not verify:
        save(root/"result.json",final)
    assert read(root/"result.json")==final
    if verify:
        save(root/"restart.json",dict(count=len(KINDS),result=digest(root/"result.json")))
    print(a,i,"verified" if verify else "completed",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=BODIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    run(**vars(cli.parse_args()))
