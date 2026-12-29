"""HOURHAND. Preserve the grade on every identical previous card. Only synthetic text."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hourhand_run as run
from hourhand_run import folder,case,screen,pin,sha,read,setup,identity,PANELS,ARMS
from intermission_mask import known,card,BITS,rows


def earlier(i):
    old=known(i)
    rr=[r for r in rows("records","intermission")if r["seed"]==i]
    assert len(rr)==576
    for r in rr:
        if r["signature"]!="none":
            value="".join(str(r[k])for k in BITS)
            assert old.setdefault(r["signature"],value)==value
    return old


def gather(h,i,p,write=False,registry=None,previous=None):
    assert p in PANELS
    d=folder(h,i)
    cfg,models,prior=run.config(h,i)if registry is None else registry
    assert cfg["seed"]==i
    old=earlier(i)if previous is None else dict(previous)
    if previous is None and p!=PANELS[0]:
        from hourhand_marks import RATINGS
        for panel in PANELS[:PANELS.index(p)]:
            source,marks=RATINGS[i,panel]
            path=d/(panel+".jsonl")
            assert path.resolve()==path and sha(path)==source
            for item,mark in zip(path.read_text(encoding="utf8").splitlines(),marks.split(),strict=True):
                card_body=json.loads(item)
                del card_body["id"]
                assert old.setdefault(pin(card_body),mark)==mark
    labels={}
    results={}
    fresh={}
    # Keep the reference structure and exact model checksums separate from the reading.
    run.same(run.sealed(d,cfg,"prior",0,"direct","check")["proof"],prior[0])
    actors={}
    parent,rec=run.hear.grouped(lambda:run.hear.lab.load(h,i,"returning","joint"))
    assert rec["sha"]==cfg["pack"] and identity(parent)==cfg["author"]
    for a in ARMS:
        with run.linked(parent,models["turn"if a=="cut"else a],a)as (_,model):
            actors[a]=model
        for j in range(12):
            x,y=[run.sealed(d,cfg,p,j,a,s)for s in ("desk","restore")]
            z=x["proof"]
            assert z==y["proof"] and z["model"]==model
            if a=="direct"and p=="prior":run.same(z,prior[j])
            if p=="change":run.before(z,run.sealed(d,cfg,"next",j,a,"desk")["proof"],i,j)
            assert all(v["reply"]["state"]==w["before"]for v,w in zip(z["history"],z["history"][1:]))
            c=case(i,p,j)
            text,=[w["reply"]["text"]for (role,_),w in zip(c["turns"],z["history"],strict=True)if role=="story"]
            key="none"
            if text:
                item=card("pagedirect"+str(c["j"]//12),c["j"],text)
                key=pin(item)
                if key not in old:assert fresh.setdefault(key,item)==item
            labels[a,j]=key
            results[a,j]=x,y
    order=sorted(fresh,key=lambda key:pin((i,"hourhand",p,key)))
    ranks={k:n for n,k in enumerate(order,1)}
    raw="".join(json.dumps(dict(id=ranks[k],**fresh[k]),ensure_ascii=False)+"\n" for k in order).encode("utf8")
    dst=d/(p+".jsonl")
    assert dst.resolve()==dst
    if write and not dst.exists():
        with dst.open("xb")as f:f.write(raw)
    assert dst.read_bytes()==raw
    code=sha(dst)
    print("HOURHAND cards",i,p,len(order),code,flush=True)
    return cfg,results,labels,old,ranks,code,actors


if __name__=="__main__":
    setup()
    gather(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],True)
