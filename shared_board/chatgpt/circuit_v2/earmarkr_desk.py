"""EARMARKRDESK. Write both sentences with simulated keys. Test when the writer goes back."""
from pathlib import Path
import argparse
import time
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from earmarkr_run import (config as setup,course,group,digest,LOCK,MODELS,VARIANTS,TRIALS,
                          read,save,sig,PANELS,folder)
from earmarkr_cases import draws
from earmark_desk import (ROUTES,collect,compare,record,sampled,appended,field,
                          restore_state,fingerprint,QUIET,MOTION,EDITOR,LIMIT,THRESHOLD)
from twins_run import aside,forecast,prefix,checkpoint,proof
from earmark_run import bits

ACTORS=(*VARIANTS,"previous")
ADDITIONAL=("aside","own","exchange","blank","change","corrected")


def directory(h,a,i,panel):
    if panel not in PANELS:
        raise ValueError("panel")
    return folder(h,a,i)/"desk"/panel


def config(h,a,i,panel):
    p=folder(h,a,i)/"exam"
    base=setup(h,a,i)
    assert read(p/"settings.json")==base
    reference=read(p/panel/"result.json")
    assert reference["stamp"]==sig(base) and len(reference["reports"])==TRIALS
    return dict(arm=a,seed=i,panel=panel,course=LOCK,base=sig(base),n=TRIALS,
         prior=digest(p/panel/"result.json"),quiet=QUIET,motion=MOTION,editor=EDITOR,
         limit=LIMIT,threshold=THRESHOLD,temperature=base["temperature"],
         engine=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py")) for k in
          ("earmarkr_desk","earmarkr_run","earmarkr_fit","earmarkr_cases","earmark_desk",
           "earmark_cell","earmark_fit","ownvoice_run","twins_run","twins_cases","coda_run",
           "notepad_desk","notepad_run","afterimage_cell","surpriser_cell",
           "ribbon_screen","bookplate_run","bookplate_world","daybook_cell")})


def sample(seed,w,atlas,r):
    tests={}
    rng=torch.Generator().manual_seed(seed).get_state()
    state=w.desk.birth()._replace(rng=rng)
    after,doc=field(tests,w,atlas,r,"start","write",(state,None),"")
    return tests,after,doc,proof(rng)


def verify_view(entry,initial):
    for k,j in (("visible","image"),("first","initial"),("initial","menu"),("owner","observed")):
        assert entry[k]==initial[j],k


def opening(p,base,writer,atlas,r,key,i,j,b,d,restart):
    stem="start%02d_%d"%(j,b)
    path=p/(stem+".json")
    snap=path.with_suffix(".pt")
    seed=draws(i,d)[b]
    report=base/("case%02d.json"%j)
    given=read(report)
    assert digest(report)==read(base/"result.json")["reports"][j]
    assert given["source"]==sig(r) and given["index"]==d
    proposal=given["variants"]["rms"][b]["first"]
    if not restart and not path.exists():
        t=time.monotonic()
        moves,after,doc,rng=sample(seed,writer,atlas,r)
        entry,_,typed=moves["start"]
        verify_view(entry,given["opening"])
        match=int(bool(proposal["ended"] and entry["submitted"] and entry["opened"]==0 and
                       sig(typed)==proposal["answer"]))
        if match and after:
            assert bits(after[0].language)==proposal["state"]
            assert proof(after[0].rng)==proposal["random"]
        bundle=record(p,stem,moves)
        cut=checkpoint(snap,after) if after else ""
        save(path,dict(setup=key,j=j,b=b,index=d,seed=seed,clock=rng,source=digest(report),
            document=sig(doc),match=match,cut=cut,seconds=time.monotonic()-t,**bundle))
    z=read(path)
    assert (z["setup"],z["j"],z["b"],z["index"],z["seed"])==(key,j,b,d,seed)
    assert digest(report)==z["source"]
    assert digest(path.with_suffix(".private"))==z["answers"]
    assert digest(path.with_suffix(".npz"))==z["actions"]
    text=read(path.with_suffix(".private"))["start"]
    a=z["entries"]["start"]
    doc=appended("",a["opened"],a["submitted"],text)
    assert sig(doc)==z["document"] and bool(z["cut"])==bool(a["complete"])
    if not z["cut"]:
        return None,doc,digest(path)
    assert z["cut"]==digest(snap)
    live=restore_state(snap)
    assert fingerprint(live[0])==a["review"]
    return live,doc,digest(path)


def branches(w,atlas,r,origins,b,restart):
    live,doc,_=origins[b]
    other=origins[1-b][1]
    modes=("linked",) if restart else ACTORS
    data=collect(w,atlas,r,origins,b,modes,True)
    if "exchange" in data:
        data["signal"]=data.pop("exchange")
    linked=w["linked"]
    fixed,paper=field(data,linked,atlas,r,"change","edit",live,doc,r["change"])
    field(data,linked,atlas,r,"corrected","check",fixed,paper)
    later,remaining=aside(data,linked,atlas,r,live,doc)
    field(data,linked,atlas,r,"exchange","check",later,other)
    field(data,linked,atlas,r,"blank","check",later,"")
    early={}
    for name,state,page in (("direct",live,doc),("own",later,remaining),("corrected",fixed,paper)):
        guess=forecast(linked,atlas,r,state,page)
        if guess:
            assert data["linked_direct" if name=="direct" else name][0]["first"]==guess["route"]
            early[name]=guess
    return data,early,prefix(data)


def request(p,w,atlas,r,key,j,b,origins,restart):
    stem="visit%02d_%d"%(j,b)
    raw=p/(stem+".json")
    start=origins[b][2]
    other=origins[1-b][2]
    if not restart and not raw.exists():
        begin=time.monotonic()
        steps,early,common=branches(w,atlas,r,origins,b,False)
        bundle=record(p,stem,steps) if steps else dict(actions="",answers="",entries={})
        save(raw,dict(setup=key,j=j,b=b,prompt=sig(r),start=start,twin=other,common=common,
             spelling=early,seconds=time.monotonic()-begin,**bundle))
    z=read(raw)
    assert (z["setup"],z["start"],z["twin"],z["prompt"],z["j"],z["b"])==(key,start,other,sig(r),j,b)
    log=z["entries"]
    assert bool(log)==bool(origins[b][0])
    if log:
        assert digest(raw.with_suffix(".npz"))==z["actions"]
        assert digest(raw.with_suffix(".private"))==z["answers"]
    included={name for name in log if name.startswith("linked_") or name in ADDITIONAL or name=="signal"}
    if restart:
        steps,early,common=branches(w,atlas,r,origins,b,True)
        assert set(steps)==included and early==z["spelling"] and common==z["common"]
        if steps:
            assert compare(p,stem,steps,{k:k for k in steps})==len(steps)
    return digest(raw),len(included),int(bool(log))


@torch.no_grad()
def run(h,a,i,panel,restart=False):
    cfg=config(h,a,i,panel)
    base=folder(h,a,i)/"exam"/panel
    p=directory(h,a,i,panel)
    if restart:
        assert read(p/"settings.json")==cfg
    else:
        p.mkdir(parents=True,exist_ok=True)
        save(p/"settings.json",cfg)
    key=sig(cfg)
    fitted,atlas=group(h,a,i)
    assert fitted["old"]["parent"] is fitted["rms"]["parent"]
    writers={k:sampled(v) for k,v in fitted["rms"].items()}
    writers["previous"]=sampled(fitted["old"]["linked"])
    _,main,extra,stamp=course(h)
    assert stamp==LOCK
    t=PANELS.index(panel)
    reports=[]
    replayed=available=0
    for j,r in enumerate((main,extra)[t]):
        d=TRIALS*t+j
        origins=[opening(p,base,writers["parent"],atlas,r,key,i,j,b,d,restart) for b in (0,1)]
        for b in (0,1):
            receipt,n,ok=request(p,writers,atlas,r,key,j,b,origins,restart)
            reports.append(receipt)
            replayed+=n
            available+=ok
        print(a,i,panel,"restart" if restart else "entered",len(reports),available,replayed,flush=True)
    result=dict(settings=key,available=available,eligible=replayed,reports=reports)
    if not restart:
        save(p/"result.json",result)
    else:
        assert read(p/"result.json")==result
        save(p/"restart.json",dict(result=digest(p/"result.json"),verified=replayed))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=MODELS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("panel",choices=PANELS)
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
