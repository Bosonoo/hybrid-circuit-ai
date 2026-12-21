"""MARGINALIA. Restore the author, then let the unspoken first contact govern access."""
from pathlib import Path
from hashlib import sha256
import argparse
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

import autograph_play as parent
import selfname_run as library
from autograph_play import (private,read,store,digest,reads,ask,decode_batch,conf,kind,LENGTH,
            STAGE,NOTES,PARENTS,RESTART,rows,signature,fingerprint,N,DRAWS)
from marginalia_cell import Select,GAIN,FITS,FEATURES
from marginalia_measure import (SOURCES,MODES,FRESH,score,asks,fit,seal,aggregate,EVENTS)

FILES=("marginalia_run","marginalia_cell","marginalia_measure","autograph_play","autograph_cases",
       "autograph_fit","selfname_run","selfname_cases","turnback_page","inset_body","inset_cell",
       "insetr_fit","polarity_cell","polarity_fit","foldback_run","bookplate_world","bookplate_cell")
VERSION="independent"
CHECK=(("word",1,"later"),("begin",0,"natural"),("begin",1,"change"))
STAGES=("development","fit","test","restart")


def folder(h,a,i):
    return h/("v2marginalia"+a+str(i))


def prior(h,a,i):
    return parent.folder(h,a,i,VERSION)


def design(h,a,i):
    p=prior(h,a,i)
    refs={k:digest(p/(k+".json")) for k in (*MODES,*FRESH)}
    q=read(p/"settings.json")
    assert q["arm"]==a and q["seed"]==i and q["version"]==VERSION
    ext=library.method(h,a,i)
    return dict(arm=a,seed=i,parent=conf(q),model=q["loaded"],count=q["count"],
          links=ext["reader"],sign=ext["decision"],old=conf(ext),views=refs,
          holdout=seal(),current=GAIN,practice=list(MODES),reserved=list(FRESH),
          replay=[list(v) for v in CHECK],files={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
          software=str(torch.__version__))


def circuit(h,a,i,cfg):
    actor,port,info=parent.inherited(h,a,i,VERSION)
    assert info["sha256"]==cfg["model"] and info["count"]==cfg["count"]
    assert read(prior(h,a,i)/"settings.json")==parent.settings(h,a,i,VERSION,info)
    body=read(library.eye.folder(h,a,i)/"settings.json")
    assert body["parent"]==info["origin"]
    field=library.restore(h,a,i,"mixed")
    old=library.fit.restore(h,i,"ordered",library.fits(h,i))
    pins=library.Pins(actor.net.embedding.weight,port)
    writer=Select(actor,port,pins,field,old)
    optics,source=library.load(h/"v2keywaylens","lines")
    tiles,stamp=library.atlas(h)
    size=dict(body=info["count"],word=library.count(field),previous=library.count(old),
              select=len(FEATURES)+1,light=source["weights"],atlas=stamp)
    return writer,optics["light"],tiles,size


def opening(writer,seed,panel):
    """Use the actual unassisted answer state, without retyping any earlier words."""
    entry=rows(panel)
    n=writer.reader
    mask=writer.port.mask
    starts={}
    book={}
    for d in DRAWS:
        noise=reads(seed,panel,d)
        story=book[str(d)]={}
        state=starts[str(d)]={}
        initial=[v["request"] for v in entry]
        story["opening"],state["opening"]=ask(n,mask,initial,noise,LENGTH[kind(panel)],None,False)
        for k in NOTES:
            story[k],state[k]=ask(n,mask,[z[k] for z in entry],noise,12,state["opening"])
    return starts,book


class Screen:
    def __init__(self,weights,tiles,words):
        self.weights=weights
        self.tiles=tiles
        self.contents=words
        self.used={}
        self.trace={}

    def view(self,d,j):
        key=d,j
        if key not in self.used:
            full=self.contents[str(d)]["opening"][j]["text"] if d>=0 else ""
            raw=library.excerpt(full,"own",j)
            seen=library.observation(self.weights,self.tiles,j,raw)
            ok=seen is not None
            if not ok:
                seen=np.empty(0,dtype=np.int16)
            self.used[key]=seen
            self.trace[key]=dict(draw=d,j=j,valid=int(ok),count=len(seen),visible=signature(raw),
                exact=int(seen.tolist()==[ord(b)-32 for b in raw]),codes=sha256(seen.tobytes()).hexdigest())
        return self.used[key]


def compare(left,right,readit):
    for r,t in zip(left,right,strict=True):
        for x,y in zip(r,t,strict=True):
            assert torch.equal(x[readit],y[readit])


def exam(writer,panel,state,screen,noise,d,event,model):
    current=fingerprint(state)
    q=asks(panel)[event]
    x,stage=writer.proposed(state,[q]*N)
    limit=64 if event in ("natural","continue") else 12
    table={}
    receipt=dict(signals=x.tolist(),memory=current,after=fingerprint(stage[1]),end={})
    selective=None
    if model is not None:
        # The access callback is the only place where the current episode can get light.
        access=[]
        def page(j):
            access.append(j)
            return screen.view(d,j)
        level,start=writer.choose(stage,x,model["learned"],page)
        action=level>0.
        assert access==torch.nonzero(action).view(-1).tolist()
        result,selective=decode_batch(writer,start,writer.port.mask,noise,limit,True)
        table["chosen"]=result
        receipt.update(decide=action.int().tolist(),voltage=level.tolist(),actual=fingerprint(selective))
    # Only the examiner has all of these alternatives. Each starts before the answer.
    for code in SOURCES:
        allow=torch.full((N,),code!="direct",dtype=torch.bool)
        index={"own":d,"other":1-d,"direct":-1,"blank":-1}[code]
        calls=[]
        def fetch(j):
            calls.append(j)
            return screen.view(index,j)
        start=writer.admit(stage,allow,fetch)
        assert len(calls)==int(allow.sum())
        out,tail=decode_batch(writer,start,writer.port.mask,noise,limit,True)
        table[code]=out
        receipt["end"][code]=fingerprint(tail)
        if selective is not None and code in ("direct","own"):
            take=(~action if code=="direct" else action)
            compare(selective,tail,take)
            assert all(out[j]==result[j] for j in torch.nonzero(take).flatten().tolist())
    receipt["view"]=[screen.trace[d,j]["codes"] for j in range(N)]
    assert current==fingerprint(state) and receipt["after"]==fingerprint(stage[1])
    assert table["direct"]==table["blank"]
    return table,receipt


def trial(author,h,a,i,panel,model,restore=False):
    writer,light,tiles,counts=author
    p=folder(h,a,i)
    f=p/(panel+".json")
    live=f.with_suffix(".private")
    meta=read(p/"settings.json")
    start=time.monotonic()
    if restore or not f.is_file():
        states,story=opening(writer,i,panel)
        screen=Screen(light,tiles,story)
        old=prior(h,a,i)
        original,proof=parent.paper(old,panel,read(old/"settings.json"))
        assert digest(old/f.name)==meta["views"][panel]
        tape={}
        trace={}
        if restore:
            previous=read(f)
            words=read(live)
        for d in DRAWS:
            k=str(d)
            assert all(story[k][b]==original[k][b] and
                       fingerprint(states[k][b])==proof["trace"][k][b] for b in story[k])
            answers=tape[k]={}
            wire=trace[k]={}
            for e in EVENTS:
                if restore and (panel,d,e) not in CHECK:
                    continue
                s=states[k][STAGE.get(e,"opening")]
                ans,z=exam(writer,panel,s,screen,reads(i,panel,d),d,e,model)
                if e!="natural":
                    assert ans["direct"]==original[k][e]
                answers[e],wire[e]=ans,z
                if restore:
                    assert words[k][e]==ans and previous["trace"][k][e]==z
            assert all(fingerprint(states[k][b])==proof["trace"][k][b] for b in story[k])
        if not restore:
            assert len(screen.trace)==N*3
            private(live,tape)
            scored=score(panel,story,tape,trace)
            store(f,dict(records=signature(scored),words=digest(live),model=signature(model),
                        config=signature(meta),panel=panel,trace=trace,seconds=time.monotonic()-start,
                        sizes=counts,light=[screen.trace[b] for b in sorted(screen.trace)]))
    doc=read(f)
    assert doc["model"]==signature(model) and doc["config"]==signature(meta)
    assert doc["sizes"]==counts and doc["panel"]==panel
    return collect(p,h,a,i,panel,doc)


def collect(p,h,a,i,panel,doc):
    file=p/(panel+".private")
    assert doc["words"]==digest(file)
    source=prior(h,a,i)
    original,cert=parent.paper(source,panel,read(source/"settings.json"))
    story=read(file)
    for d in story:
        for key,trial in story[d].items():
            assert doc["trace"][d][key]["memory"]==cert["trace"][d][STAGE.get(key,"opening")]
            if key!="natural":
                assert trial["direct"]==original[d][key]
    r=score(panel,original,story,doc["trace"])
    assert signature(r)==doc["records"] and len(r)==len(EVENTS)*N*2
    return r


def confirmed(p,data,model,i):
    report=aggregate(data,model,i)
    return dict(settings=digest(p/"settings.json"),fit=digest(p/"fit.json"),
                tests=[digest(p/(panel+".json")) for panel in FRESH],
                data=signature(data),choices=signature(report["choices"]),
                totals=report["summary"],decision=report["decision"])


def course(p,data,i):
    return dict(settings=digest(p/"settings.json"),inputs=[digest(p/(v+".json")) for v in MODES],
                training=signature(data),weights=fit(data,i),count=len(data))


@torch.inference_mode()
def run(h,a,i,stage):
    cfg=design(h,a,i)
    p=folder(h,a,i)
    if stage=="development":
        p.mkdir(exist_ok=True)
        if not (p/"settings.json").is_file():
            store(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    if stage=="fit":
        rows=[]
        for panel in MODES:
            doc=read(p/(panel+".json"))
            assert doc["model"]==signature(None) and doc["config"]==signature(cfg)
            rows.extend(collect(p,h,a,i,panel,doc))
        result=course(p,rows,i)
        if not (p/"fit.json").is_file():
            store(p/"fit.json",result)
        assert result==read(p/"fit.json")
        print(a,i,"frozen",result["count"],digest(p/"fit.json"),flush=True)
        return
    trained=stage!="development"
    if trained:
        fitdata=read(p/"fit.json")
        assert fitdata["inputs"]==[digest(p/(v+".json")) for v in MODES]
        assert fitdata["settings"]==digest(p/"settings.json")
        model=fitdata["weights"]
        assert set(model)==set(FITS)
    else:
        model=None
    module=circuit(h,a,i,cfg)
    data=[]
    again=stage=="restart"
    for name in FRESH if trained else MODES:
        data.extend(trial(module,h,a,i,name,model,again))
        print(a,i,name,len(data),flush=True)
    if trained:
        record=confirmed(p,data,model,i)
        if not again and not (p/"result.json").is_file():
            store(p/"result.json",record)
        assert record==read(p/"result.json")
        if again:
            r=dict(source=digest(p/"result.json"),repeated=len(CHECK)*N,
                checks=[list(x) for x in CHECK])
            if not (p/"restart.json").is_file():
                store(p/"restart.json",r)
            assert read(p/"restart.json")==r
        print(a,i,stage,record["decision"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("stage",choices=STAGES)
    run(**vars(parser.parse_args()))
