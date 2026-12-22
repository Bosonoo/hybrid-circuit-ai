"""FORELEAF. An optional look at the writer's own paper after a long visit."""
from pathlib import Path
import sys
import argparse
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleaf_run as access
import flyleaf_cell as relay
import endpaper_run as ending
import captioner_run as optic
import foreleaf_cases as c
from flyleaf_run import base,signature,digest,read,store,private,fingerprint,PARENTS
from endpaper_run import COURSES,PANEL,DOUBLES,N,LIMIT,src
from foldback_cases import excerpt
from byheart_cell import FIELDS

FILES=tuple(dict.fromkeys(("foreleaf_cases","foreleaf_run","endpaper_cases","endpaper_run",
        *optic.FILES,*access.FILES)))


def folder(h,a,i,k):
    return h/("v2foreleaf"+k+a+str(i))


def design(h,a,i,k,get=read):
    p=ending.original(h,a,i,k)
    r=ending.folder(h,a,i,k)
    actor=get(p/"settings.json")
    assert get(r/"settings.json")==ending.spec(h,a,i,k)
    assert get(r/"restart.json")==ending.receipt(r,get(r/"result.json"))
    ref=access.folder(h,a,i)
    assert get(ref/"restart.json")==access.proof(ref,get(ref/"result.json"))
    assert get(ref/"settings.json")==access.config(h,a,i)
    opticref=optic.config(h,a,i,k,actor)
    return dict(**dict(opticref,code={f:digest(Path(__file__).with_name(f+".py")) for f in FILES},
                   seal=c.seal(),step=LIMIT,replay=[list(row) for row in c.REPLAY]),
            endpoint=digest(r/"restart.json"),first=digest(ref/"restart.json"),
            contacts=digest(ref/"fit.json"),viewport=c.SIZE,preview=relay.LIMIT,
            method=signature(base.library.method(h,a,i)),line_cap=64,short_cap=12)


def load(h,a,i,k,ref):
    reader,port,light,tiles=optic.writer(h,a,i,k,ref)
    lib=base.library
    pins=lib.Pins(reader.net.embedding.weight,port)
    word=access.Return(lib.restore(h,a,i,"mixed"))
    polarity=lib.fit.restore(h,i,"ordered",lib.fits(h,i))
    return base.Select(reader,port,pins,word,polarity),light,tiles


def traces(writer,rails,docs):
    # Only independently recorded produced pieces. No lesson label or owner input.
    out=[]
    for books in docs:
        early=relay.charged(N)
        recent=np.zeros((N,relay.WIDTH))
        pages=[]
        for j,b in enumerate(books):
            messages=[]
            for key in ("opening","story"):
                if key in b:
                    decoded=writer.decode(b[key]["ids"])
                    assert decoded==b[key]["text"]
                    messages.append(decoded)
                    early[j]=relay.update(rails,early[j],decoded)
                    recent[j]=relay.rc.append(rails,recent[j],decoded)
            pages.append("\n".join(messages))
        out.append((early,recent,pages))
    return out


class Display:
    def __init__(self,light,tiles,d,pages):
        self.light=light
        self.tiles=tiles
        self.d=d
        self.pages=pages
        self.memory={}
        self.info={}

    def read(self,which,j):
        assert which!="direct"
        b=(which,j)
        if b not in self.info:
            text=self.pages[1-self.d if which=="other" else self.d][j]
            raw=excerpt(text,which,j)
            seen=base.library.observation(self.light,self.tiles,j,raw)
            ok=seen is not None
            if not ok:
                seen=np.empty(0,dtype=np.int16)
            self.memory[b]=seen
            self.info[b]=dict(image=signature(raw),valid=int(ok),chars=len(raw),
                   exact=int(ok and seen.tolist()==[ord(v)-32 for v in raw]),symbols=signature(seen.tolist()))
        return self.memory[b]


def enact(world,z,parameters,passages,panel,d):
    writer,light,tiles=world
    page=Display(light,tiles,d,[row[2] for row in passages])
    rails=relay.rc.alphabet()
    early,recent,_=passages[d]
    other=passages[1-d][0]
    before=src.key(z)
    out={}
    for k,question in c.prompts(panel).items():
        x,stage=writer.proposed(z[1],[question]*N)
        held=fingerprint(stage[1])
        cap=64 if k=="line" else 12
        calls=[]
        def show(j):
            calls.append(j)
            return page.read("own",j)
        chosen,v,sim,guess,steps=relay.choose(writer,stage,x,rails,early,parameters["early"],show)
        assert calls==np.flatnonzero(v>0.).tolist()
        responses={}
        after={}
        def issue(arm,boot):
            responses[arm],state=base.decode_batch(writer,boot,writer.port.mask,None,cap,True)
            after[arm]=fingerprint(state)
            assert held==fingerprint(stage[1]) and before==src.key(z)
        issue("chosen",chosen)
        # Examiner only. Branches cannot affect choice. Display cache keys are
        # exact view identities within a draw, no cross-draw or actor state.
        for view in c.VIEWS:
            charge=writer.admit(stage,torch.full((N,),view!="direct",dtype=torch.bool),
                             lambda j:page.read(view,j))
            issue(view,charge)
        recs=[]
        probe=relay.signature(rails,[r["text"] for r in guess])
        for j in range(N):
            rec=dict(zip(FIELDS,x[j].tolist(),strict=True))
            rec.update(match=float(sim[j]),opposite=relay.rc.signal(other[j,:-1],probe[j]),
                 recent=relay.rc.signal(recent[j],probe[j]),
                 noise=relay.rc.signal(early[j,:-1],np.roll(probe[j],relay.rc.TURN)),
                 current=0.)
            recs.append(rec)
        values=relay.decisions(recs,parameters)
        assert np.allclose(values["early"],v,rtol=0.,atol=1.e-8)
        contacts=[]
        for j in range(N):
            take={m:int(values["early" if m=="chosen" else m][j]>0.) for m in c.MODES if m not in c.VIEWS}
            assert take["chosen"]==int(j in calls)
            assert responses["chosen"][j]==responses["own" if j in calls else "direct"][j]
            contacts.append(dict(look=take,level=float(v[j]),similar=float(sim[j]),
                    steps=steps[j],preview=signature(guess[j]),proposal=signature(x[j].tolist()),
                    rate=float(early[j,-1]),access=int(j in calls)))
        seen={v:[page.info[v,j] for j in range(N)] for v in c.VIEWS if v!="direct"}
        out[k]=dict(answers=responses,contacts=contacts,after=after,read=seen,head=held,
                 initial=before,trace=signature(early.tolist()))
    return out


def item(q,panel,d):
    return q/(panel+str(d)+".json")


def inputs(s,panel,d,cfg,basis):
    return dict(config=digest(s/"settings.json"),panel=panel,draw=d,endpoint=basis["entries"][d]["final"],
             questions=signature(c.prompts(panel)),source=basis["input"],body=cfg["weights"])


def verify(q,p,r,cfg,panel,d,get=read):
    path=item(q,panel,d)
    rec=get(path)
    data=path.with_suffix(".private")
    source=get(p/(panel+".json"))
    assert source["proof"]==digest(p/(panel+".private"))
    docs=read(p/(panel+".private"))
    basis=get(r/(panel+".json"))
    assert basis["input"]==digest(p/(panel+".json"))
    assert rec["input"]==inputs(q,panel,d,cfg,basis) and rec["proof"]==digest(data)
    assert digest(ending.at(r,panel,d))==rec["input"]["endpoint"]
    block=read(data)
    assert set(block)==set(c.TEST)
    for k,w in block.items():
        assert w["initial"]==source["replay"][d]["state"]==basis["entries"][d]["states"][str(LIMIT)]
        assert all(t["access"]==t["look"]["chosen"] for t in w["contacts"])
        assert len(w["contacts"])==N and len(w["answers"]["chosen"])==N
    trials=c.records(panel,d,docs,block)
    assert signature(trials)==rec["trials"] and len(trials)==N*4
    return trials,block


def finish(q,rows):
    assert len(rows)==384
    scores,pairs=c.summary(rows)
    return dict(setup=digest(q/"settings.json"),inputs=[digest(item(q,v,d)) for v in PANEL for d in DOUBLES],
         trials=signature(rows),pairs=signature(pairs),totals=scores,decision=c.verdict(rows,scores,pairs))


def proof(q):
    return dict(result=digest(q/"result.json"),replay=[digest(item(q,v,d)) for v,d in c.REPLAY],
          trials=2*N*4,routes=6*2*N*4)


@torch.inference_mode()
def run(h,a,i,k,restart=False):
    cfg=design(h,a,i,k)
    q=folder(h,a,i,k)
    r=ending.folder(h,a,i,k)
    p=ending.original(h,a,i,k)
    q.mkdir(exist_ok=True)
    if not restart and not (q/"settings.json").exists():
        store(q/"settings.json",cfg)
    assert read(q/"settings.json")==cfg
    world=load(h,a,i,k,cfg)
    params=read(access.folder(h,a,i)/"fit.json")["weights"]
    rows=[]
    for panel in PANEL:
        _,basis,_=ending.verify_panel(r,p,panel)
        docs=read(p/(panel+".private"))
        passages=traces(world[0],relay.rc.alphabet(),docs)
        for d in DOUBLES:
            path=item(q,panel,d)
            if not path.exists() or (restart and (panel,d) in c.REPLAY):
                assert path.exists() or not restart
                start=time.monotonic()
                z=ending.read_state(ending.at(r,panel,d),basis["entries"][d]["states"][str(LIMIT)])
                block=enact(world,z,params,passages,panel,d)
                trials=c.records(panel,d,docs,block)
                data=path.with_suffix(".private")
                if not data.exists() and not restart:
                    private(data,block)
                assert read(data)==block
                if not path.exists():
                    store(path,dict(input=inputs(q,panel,d,cfg,basis),proof=digest(data),
                       trials=signature(trials),elapsed=time.monotonic()-start))
                print(a,i,k,panel,d,len(trials),flush=True)
            cohort,_=verify(q,p,r,cfg,panel,d)
            rows.extend(cohort)
    result=finish(q,rows)
    path=q/"result.json"
    if not restart and not path.exists():
        store(path,result)
    assert result==read(path)
    if restart:
        witness=q/"restart.json"
        if not witness.is_file():
            store(witness,proof(q))
        assert read(witness)==proof(q)
    print(a,i,k,restart,result["decision"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("k",choices=COURSES)
    parser.add_argument("--restart",action="store_true")
    run(**vars(parser.parse_args()))
