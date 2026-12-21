"""EARMARKDESK. Independent physical actions from the original simulated TWINS openings."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from twins_run import (exam,LOCK as OLD,field,sampled,record,folder as source,config as original,
                       read,digest,sig,save,restore_state,fingerprint,MODELS,RESERVE)
from twins_cases import appended
from earmark_fit import actors,folder as study,LOCK,settings
from earmark_cases import VARIANTS
from ownvoice_run import substitute,same
from notepad_desk import QUIET,MOTION,EDITOR,LIMIT,THRESHOLD


ROUTES=(("direct","check"),("chat","read"),("cancel","quiet"))


def directory(h,a,i):
    return study(h,a,i)/"desk"


def ref(h,a,i):
    return source(h,a,i)/"held"


def config(h,a,i):
    q=ref(h,a,i)
    p=study(h,a,i)
    assert read(p/"settings.json")==settings(h,a,i)
    assert read(q/"settings.json")==dict(original(h,a,i),variant="held")
    assert read(q/"restart.json")["verification"]==digest(q/"result.json")
    return dict(arm=a,seed=i,parent=digest(q/"settings.json"),fit=digest(p/"result.json"),
         source=digest(q/"result.json"),restart=digest(q/"restart.json"),fresh=LOCK,
         earlier=OLD,mode="development",n=RESERVE,quiet=QUIET,motion=MOTION,
         editor=EDITOR,limit=LIMIT,gate=THRESHOLD,engine=str(torch.__version__),
         code={k:digest(Path(__file__).with_name(k+".py")) for k in
          ("earmark_desk","earmark_cell","earmark_cases","earmark_fit","ownvoice_run","twins_run",
           "twins_cases","notepad_desk","notepad_run","afterimage_cell","surpriser_cell",
           "ribbon_screen","bookplate_run","bookplate_world","daybook_cell")})


def origin(q,j,b):
    stem="start%02d_%d"%(j,b)
    file=q/(stem+".json")
    raw=read(file)
    ep=q/("episode%02d_%d.json"%(j,b))
    assert digest(ep)==read(q/"result.json")["episodes"][2*j+b]
    assert read(ep)["start"]==digest(file)
    assert raw["settings"]==sig(read(q/"settings.json"))
    assert (raw["j"],raw["b"])==(j,b)
    assert digest(file.with_suffix(".private"))==raw["answers"]
    assert digest(file.with_suffix(".npz"))==raw["actions"]
    text=read(file.with_suffix(".private"))["start"]
    first=raw["entries"]["start"]
    doc=appended("",first["opened"],first["submitted"],text)
    assert raw["document"]==sig(doc)
    assert bool(raw["cut"])==bool(first["complete"])
    if not raw["cut"]:
        return None,doc,digest(file)
    snap=file.with_suffix(".pt")
    assert raw["cut"]==digest(snap)
    live=restore_state(snap)
    assert first["review"]==fingerprint(live[0])
    return live,doc,digest(file)


def crossed(live,other):
    if live is None or other is None:
        return None
    page,cursor=live
    h=page.language
    alt=other[0].language[-1][-1]
    new=substitute(h,alt)
    assert same(substitute(new,h[-1][-1]),h)
    trans=page._replace(language=new)
    assert torch.equal(trans.rng,page.rng) and trans.memory is page.memory
    return trans,cursor


def collect(w,atlas,r,origins,b,modes,exchange):
    live,doc,_=origins[b]
    other=origins[1-b][0]
    old=[fingerprint(x[0][0]) if x[0] else "" for x in origins]
    data={}
    for mode in modes:
        for key,task in ROUTES:
            field(data,w[mode],atlas,r,mode+"_"+key,task,live,doc)
    if exchange:
        moved=crossed(live,other)
        field(data,w["linked"],atlas,r,"exchange","check",moved,doc)
    assert old==[fingerprint(x[0][0]) if x[0] else "" for x in origins]
    if live:
        for k in modes:
            for key,_ in ROUTES:
                base=data["linked_"+key][0]
                step=data[k+"_"+key][0]
                for prop in ("before","visible","owner","initial","first","page_before"):
                    assert step[prop]==base[prop],(k,key,prop)
        if "exchange" in data:
            for prop in ("visible","owner","initial","first","page_before"):
                assert data["exchange"][0][prop]==data["linked_direct"][0][prop]
    return data


def compare(q,stem,steps,mapping):
    log=read(q/(stem+".json"))
    assert log["answers"]==digest(q/(stem+".private"))
    assert log["actions"]==digest(q/(stem+".npz"))
    words=read(q/(stem+".private"))
    with np.load(q/(stem+".npz"),allow_pickle=False) as npz:
        for key,previous in mapping.items():
            row,tape,typed=steps[key]
            assert row==log["entries"][previous] and typed==words[previous]
            assert np.array_equal(npz[previous],tape)
    return len(mapping)


def attempt(q,dest,w,atlas,r,j,b,origins,tag,restart):
    stem="desk%02d_%d"%(j,b)
    file=dest/(stem+".json")
    before=origins[b][2]
    peer=origins[1-b][2]
    if not file.exists() and not restart:
        t0=time.monotonic()
        data=collect(w,atlas,r,origins,b,VARIANTS,True)
        count=0
        if data:
            count=compare(q,"episode%02d_%d"%(j,b),data,{"parent_"+k:k for k,_ in ROUTES})
        bundle=record(dest,stem,data) if data else dict(actions="",answers="",entries={})
        save(file,dict(j=j,b=b,cfg=tag,start=before,peer=peer,prompt=sig(r),same=count,
            seconds=time.monotonic()-t0,**bundle))
    z=read(file)
    assert (z["cfg"],z["start"],z["peer"],z["prompt"])==(tag,before,peer,sig(r))
    assert bool(z["entries"])==bool(origins[b][0]) and len(z["entries"]) in (0,12,13)
    if z["entries"]:
        assert digest(dest/(stem+".npz"))==z["actions"]
        assert digest(dest/(stem+".private"))==z["answers"]
    if restart:
        restored=collect(w,atlas,r,origins,b,("linked",),True)
        requested={"linked_"+k for k,_ in ROUTES}|{"exchange"}
        assert set(restored)==(set(z["entries"])&requested)
        if restored:
            assert compare(dest,stem,restored,{k:k for k in restored})==len(restored)
    return digest(file),int(bool(z["entries"])),int("exchange" in z["entries"])


@torch.no_grad()
def run(h,a,i,restart=False):
    assert i==1
    dest=directory(h,a,i)
    q=ref(h,a,i)
    opts=config(h,a,i)
    rows,seal=exam(h)
    assert sig(seal)==OLD and len(rows)==RESERVE
    group,atlas,_=actors(h,a,i)
    actors0={k:sampled(v) for k,v in group.items()}
    if restart:
        assert read(dest/"settings.json")==opts
    else:
        dest.mkdir(exist_ok=True)
        save(dest/"settings.json",opts)
    known=[]
    restored=0
    pairs=0
    for j,r in enumerate(rows):
        from_file=[origin(q,j,b) for b in (0,1)]
        for b in (0,1):
            sha,ok,other=attempt(q,dest,actors0,atlas,r,j,b,from_file,sig(opts),restart)
            known.append(sha)
            restored+=ok
            pairs+=other
        print(a,i,"checked" if restart else "tried",len(known),restored,pairs,flush=True)
    receipt=dict(config=sig(opts),available=restored,swaps=pairs,sources=known)
    if restart:
        assert read(dest/"result.json")==receipt
        save(dest/"restart.json",dict(source=digest(dest/"result.json"),
              verified=restored*len(ROUTES)+pairs,available=restored))
    else:
        save(dest/"result.json",receipt)


if __name__=="__main__":
    x=argparse.ArgumentParser()
    x.add_argument("h",type=Path)
    x.add_argument("a",choices=MODELS)
    x.add_argument("i",type=int,choices=(1,))
    x.add_argument("--restart",action="store_true")
    run(**vars(x.parse_args()))
