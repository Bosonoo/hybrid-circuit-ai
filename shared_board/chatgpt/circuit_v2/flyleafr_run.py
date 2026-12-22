"""FLYLEAFR. A stale opening can be inhibited during the next choice."""
from pathlib import Path
import sys
import argparse
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from tokenizers import Tokenizer
from flyleaf_run import (FRESH,N,DRAWS,PARENTS,STAGE,EVENTS,OFFSET,signature,base,tp,
                         read,store,digest,private,fingerprint,decode_batch,asks,cell,Return,
                         history,features,decoder,proof)
import flyleaf_run as first
import flyleafr_cell as guard
import flyleafr_measure as exam


FILES=("flyleafr_cases","flyleafr_cell","flyleafr_measure","flyleafr_run",*first.FILES)


def folder(h,a,i):
    return h/("v2flyleafr"+a+str(i))


def config(h,a,i):
    p=first.folder(h,a,i)
    model=read(p/"fit.json")
    assert read(p/"restart.json")==proof(p,read(p/"result.json"))
    assert first.config(h,a,i)==read(p/"settings.json")
    return dict(arm=a,seed=i,writer=digest(p/"settings.json"),practice=digest(p/"fit.json"),
        previous=digest(p/"restart.json"),head=signature(model["weights"]["early"]),
        training=exam.course.seal(),moments=guard.WIDTH,retain=guard.KEEP,ridge=guard.RIDGE,
        rails=guard.SEED,persistent=1,allocated=guard.N*(guard.WIDTH+1)+1,
        software=str(torch.__version__),
        code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def pieces(h):
    codec=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    return lambda s:[k+OFFSET for k in codec.encode(s).ids]


def study(h,a,i,cfg,get=read):
    r=first.folder(h,a,i)
    early=get(r/"fit.json")
    assert early["settings"]==signature(get(r/"settings.json"))
    wires=exam.train(pieces(h))
    return dict(settings=signature(cfg),practice=480,items=cfg["training"],
                weights=dict(frozen=early["weights"],charge=wires))


def turn(writer,charge,panel):
    # Schedule lines through the same input interface. All topic branches
    # start after the same opening. The policy never receives a branch number.
    prompts=base.rows(panel)
    receive=lambda x,k:charge.listen(x,[writer.reader.tokens(v[k]) for v in prompts])
    first=receive(guard.initial(N),"request")
    return {"opening":first,**{e:receive(first,e) for e in base.NOTES}}


def answer(writer,light,tiles,i,panel,weight):
    wire=guard.Charge(weight['charge']['ordered'])
    states,story=base.opening(writer,i,panel)
    rails=cell.rc.alphabet()
    trace=history(writer,rails,states,story)
    turns=turn(writer,wire,panel)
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
            q=[asks(panel)[e]]*N
            state=wire.listen(turns[label],[writer.reader.tokens(t) for t in q])
            x,stage=writer.proposed(s,q)
            held=fingerprint(stage[1])
            calls=[]
            def open_page(j):
                calls.append(j)
                return screen.view(d,j)
            commit,level,similar,guess,n,take=guard.contact(writer,stage,x,rails,latest,
                weight['frozen']['early'],state,open_page)
            requested=np.flatnonzero(take).tolist()
            assert requested==calls
            assert prior==fingerprint(s) and held==fingerprint(stage[1])
            limit=64 if e in ("natural","continue") else 12
            replies,after=decode_batch(writer,commit,writer.port.mask,None,limit,True)
            assert prior==fingerprint(s) and held==fingerprint(stage[1])
            out[k][e]=replies
            for j in range(N):
                log.append(dict(panel=panel,event=e,draw=d,j=j,look=int(take[j]),
                   before=float(turns[label][j]),stale_drive=float(state[j]),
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
    before=first.folder(h,a,i)
    trace=get(before/(panel+".json"))["trace"]
    index=exam.replay(pieces(h),weights["charge"])["ordered"]
    z=cell.decisions(rows,weights["frozen"])["early"]
    assert len(rows)==len(rec["trace"])==168
    for v,r,b,o in zip(z,rows,rec['trace'],trace,strict=True):
        e,d,j=r["event"],str(r["draw"]),r["j"]
        old=doc["trace"][d][e]
        assert all(b[x]==r[x] for x in ("panel","event","draw","j"))
        assert b["initial"]==old["memory"] and b["ready"]==old["after"]
        assert b["numerical"]==signature(old["signals"][j])
        assert b["rate"]==r["remaining"] and b["preview"]==r["prefix"]
        assert abs(b["comparison"]-r["match"])<=1.e-12 and abs(b["level"]-v)<=1.e-8
        assert all(b[k]==o[k] for k in ("initial","ready","numerical","preview","level","comparison"))
        assert (b["before"],b["stale_drive"])==index[panel,j,e]
        assert b["look"]==int(v>0. and b["stale_drive"]<=0.) and 1<=b["moves"]<=b["batch"]<=cell.LIMIT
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
    tokens=pieces(h)
    contrasts,check=exam.contrast(tokens,model["charge"])
    currents=exam.replay(tokens,model["charge"])
    totals,choices,joint,decision=exam.report(rows,model["frozen"],currents,check)
    prev=get(first.folder(h,a,i)/"result.json")
    for t in totals:
        if t["mode"]=="none":
            assert dict(t,mode="early") in prev["totals"]
    assert [(r["event"],r["j"],r["look"]) for r in choices if r["mode"]=="ordered"]==[
            (r["event"],r["j"],r["look"]) for r in log]
    doc=dict(source=digest(u/"restart.json"),settings=digest(p/"settings.json"),fit=digest(p/"fit.json"),
            inputs=[digest(p/(v+".json")) for v in FRESH],items=signature(rows),
            ticks=sum(r["moves"] for r in log),calls=sum(r["batch"] for r in log if r["j"]==0),
            response=signature(log),choices=signature(choices),pairs=signature(joint),
            totals=totals,decision=decision,contrast=signature(contrasts))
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
            active,records=answer(writer,light,tiles,i,panel,w)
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
