"""FLYLEAF. Fit from earlier practice, then let the actual writer decide before the view."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from tokenizers import Tokenizer
from book_reply import OFFSET
from autograph_cases import MODES,FRESH,STAGE,DRAWS,N,PARENTS,signature
from marginalia_run import read,store,digest,private,fingerprint,decode_batch
from marginalia_measure import asks,EVENTS
import marginalia_run as base
import turnpage_run as tp
from turnpage_cell import Return
import flyleaf_cell as cell
import flyleaf_measure as exam

FILES=("flyleaf_cell","flyleaf_measure","flyleaf_run","turnpage_cell","turnpage_run","inset_body",
       "resonance_cell","byheart_cell","marginalia_measure","marginalia_cell","marginalia_run",
       "book_reply","refrain_run")


def folder(h,a,i):
    return h/("v2flyleaf"+a+str(i))


def config(h,a,i):
    p=base.folder(h,a,i)
    cfg=base.design(h,a,i)
    assert read(p/"settings.json")==cfg
    assert read(p/"restart.json")["source"]==digest(p/"result.json")
    return dict(arm=a,seed=i,writer=cfg["model"],practice=digest(p/"fit.json"),
          input=digest(p/"settings.json"),alphabet=digest(h/"v2books/edition1/alphabet.json"),
          panels=list(MODES+FRESH),cap=cell.LIMIT,columns=cell.WIDTH,drop=cell.DROP,
          seed_letters=cell.rc.SEED,retention=cell.rc.KEEP,shift=cell.rc.TURN,
          length=cell.rc.CAP,cost=cell.COST,software=str(torch.__version__),
          code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def features(h,a,i,v,p,decode,rails,get=read):
    doc=get(p/(v+".json"))
    data=base.collect(p,h,a,i,v,doc)
    source=base.prior(h,a,i)
    orig=get(source/(v+".json"))
    assert orig["proof"]==digest(source/(v+".private"))
    return exam.versions(rails,data,read(source/(v+".private")),read(p/(v+".private")),decode)


def decoder(h):
    codec=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    return lambda ids:codec.decode([k-OFFSET for k in ids])


def study(h,a,i,cfg,get=read):
    p=base.folder(h,a,i)
    train=get(p/"fit.json")
    assert train["inputs"]==[digest(p/(v+".json")) for v in MODES]
    rails=cell.rc.alphabet()
    rows=[]
    for v in MODES:
        rows.extend(features(h,a,i,v,p,decoder(h),rails,get))
    assert len(rows)==336 and all(r["panel"] in MODES for r in rows)
    w=cell.calibrate(rows)
    assert np.allclose(w["seven"],train["weights"]["learned"],atol=1.e-8,rtol=1.e-10)
    return dict(settings=signature(cfg),items=signature(rows),practice=len(rows),weights=w,
        files=[digest(p/(v+".json")) for v in MODES])


def history(writer,rails,states,story):
    # No answer labels or printed document are used to update the activity.
    fresh={}
    for d in DRAWS:
        k=str(d)
        utter=story[k]
        seen=fresh[k]={}
        for x in states[k]:
            before=cell.charged(N) if x=="opening" else seen["opening"]
            seen[x]=cell.remember(rails,before,[u["ids"] for u in utter[x]],writer.decode)
    return fresh


def answer(writer,light,tiles,i,panel,weight):
    states,story=base.opening(writer,i,panel)
    rails=cell.rc.alphabet()
    trace=history(writer,rails,states,story)
    screen=base.Screen(light,tiles,story)
    out={}
    log=[]
    for d in DRAWS:
        k=str(d)
        out[k]={}
        for e in EVENTS:
            label=STAGE.get(e,"opening")
            s=states[k][label]
            latest=trace[k][label]
            prior=fingerprint(s)
            x,stage=writer.proposed(s,[asks(panel)[e]]*N)
            held=fingerprint(stage[1])
            calls=[]
            def open_page(j):
                calls.append(j)
                return screen.view(d,j)
            commit,level,similar,guess,n=cell.choose(writer,stage,x,rails,latest,weight,open_page)
            requested=np.flatnonzero(level>0.).tolist()
            assert requested==calls
            assert prior==fingerprint(s) and held==fingerprint(stage[1])
            limit=64 if e in ("natural","continue") else 12
            replies,after=decode_batch(writer,commit,writer.port.mask,None,limit,True)
            assert prior==fingerprint(s) and held==fingerprint(stage[1])
            out[k][e]=replies
            for j in range(N):
                log.append(dict(panel=panel,event=e,draw=d,j=j,look=int(level[j]>0.),
                   level=float(level[j]),comparison=float(similar[j]),rate=float(latest[j,-1]),
                   preview=signature(guess[j]["ids"]),moves=n[j],batch=max(n),initial=prior,ready=held,
                   numerical=signature(x[j].tolist()),response=signature(replies[j]),
                   received=screen.trace[d,j]["codes"] if j in calls else "none"))
    return out,log


def verify(h,a,i,panel,weights,get=read):
    p=folder(h,a,i)
    src=tp.folder(h,a,i)
    rec=get(p/(panel+".json"))
    assert rec["source"]==digest(src/(panel+".json")) and rec["contact"]==signature(weights)
    assert rec["configuration"]==digest(p/"settings.json") and rec["fit"]==digest(p/"fit.json")
    path=p/(panel+".private")
    assert rec["private_proof"]==digest(path)
    out=read(path)
    rows=features(h,a,i,panel,src,decoder(h),cell.rc.alphabet(),get)
    doc=get(src/(panel+".json"))
    z=cell.decisions(rows,weights)["early"]
    assert len(rows)==len(rec["trace"])==168
    for v,r,b in zip(z,rows,rec["trace"],strict=True):
        e,d,j=r["event"],str(r["draw"]),r["j"]
        old=doc["trace"][d][e]
        assert all(b[x]==r[x] for x in ("panel","event","draw","j"))
        assert b["initial"]==old["memory"] and b["ready"]==old["after"]
        assert b["numerical"]==signature(old["signals"][j])
        assert b["rate"]==r["remaining"] and b["preview"]==r["prefix"]
        assert abs(b["comparison"]-r["match"])<=1.e-12 and abs(b["level"]-v)<=1.e-8
        assert b["look"]==int(v>0.) and 1<=b["moves"]<=b["batch"]<=cell.LIMIT
        field="own" if b["look"] else "direct"
        assert b["received"]==(old["view"][j] if b["look"] else "none")
        assert b["response"]==signature(out[d][e][j])==r[field+"_reply"]
    return rows,rec["trace"]


def verdict(h,a,i,model,get=read):
    p=folder(h,a,i)
    u=tp.folder(h,a,i)
    assert get(u/"restart.json")==tp.replay(u) and get(u/"settings.json")==tp.settings(h,a,i)
    assert get(u/"result.json")["inputs"]==[digest(u/(v+".json")) for v in FRESH]
    rows=[]
    log=[]
    for v in FRESH:
        trials,live=verify(h,a,i,v,model,get)
        rows.extend(trials)
        log.extend(live)
    totals,choices,joint=exam.report(rows,model)
    decision=exam.verdict(totals,joint)
    doc=dict(source=digest(u/"restart.json"),settings=digest(p/"settings.json"),fit=digest(p/"fit.json"),
            inputs=[digest(p/(v+".json")) for v in FRESH],items=signature(rows),
            ticks=sum(r["moves"] for r in log),calls=sum(r["batch"] for r in log if r["j"]==0),
            response=signature(log),choices=signature(choices),pairs=signature(joint),
            totals=totals,decision=decision)
    return doc,choices,joint,log


def proof(p,doc):
    return dict(first=digest(p/"result.json"),count=336,signals=doc["response"],
                outcomes=doc["choices"],pairs=doc["pairs"])


@torch.inference_mode()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    header=p/"settings.json"
    fitted=p/"fit.json"
    if phase=="fit" and not header.exists():
        store(header,cfg)
    assert read(header)==cfg
    trained=study(h,a,i,cfg)
    if not fitted.exists():
        assert phase=="fit"
        store(fitted,trained)
    assert trained==read(fitted)
    if phase=="fit":
        print(a,i,phase,trained["practice"],digest(fitted),flush=True)
        return
    w=trained["weights"]
    src=tp.folder(h,a,i)
    assert read(src/"restart.json")==tp.replay(src)
    writer,light,tiles,_=base.circuit(h,a,i,base.design(h,a,i))
    writer.field=Return(writer.field)
    repeat=phase=="restart"
    for panel in FRESH:
        path=p/(panel+".json")
        raw=p/(panel+".private")
        if not path.exists() or repeat:
            start=time.monotonic()
            active,records=answer(writer,light,tiles,i,panel,w["early"])
            if not raw.exists() and not repeat:
                private(raw,active)
            assert read(raw)==active
            if not repeat:
                store(path,dict(source=digest(src/(panel+".json")),contact=signature(w),
                       configuration=digest(header),fit=digest(fitted),trace=records,
                       seconds=time.monotonic()-start,private_proof=digest(raw)))
            assert read(path)["trace"]==records
        verify(h,a,i,panel,w)
        print(a,i,phase,panel,flush=True)
    doc=verdict(h,a,i,w)[0]
    path=p/"result.json"
    if not repeat and not path.is_file():
        store(path,doc)
    assert read(path)==doc
    if repeat:
        if not (p/"restart.json").exists():
            store(p/"restart.json",proof(p,doc))
        assert read(p/"restart.json")==proof(p,doc)
    print(a,i,phase,doc["decision"],doc["calls"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=("fit","test","restart"))
    run(**vars(cli.parse_args()))
