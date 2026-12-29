"""Blind extracts of whole synthetic context. Inference never reads these files."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_run as trial
from openhouse_run import (identity,fit,fresh,hear,room,look,ARMS,PANELS,folder,pin,indices,
                           setup,sha,verify)
from hourhand_mask import earlier,card,BITS,rows


def known(i):
    old={}
    for study in ("teatime","teacup","saucer"):
        for l in rows("lines",study):
            if l["seed"]==i and l["rank"]:
                bits=str(l["natural"])+str(l["useful"])
                assert old.setdefault(l["card"],bits)==bits
    return old,earlier(i)


def extract(i,p,n,data):
    if p=="desk":
        c=hear.deck(i)[n]
        text,=[z["reply"]["text"]for (role,_),z in zip(c["turns"],data["history"],strict=True)if role=="story"]
        yield 0,(card("pagedirect"+str(c["j"]//12),c["j"],text)if text else None)
    else:
        previous=[]
        for k,(s,z)in enumerate(zip(trial.group(p)[n],data["log"],strict=True)):
            answer=z["reply"]["text"]
            if answer.strip() and fresh.ROLES[k]!="quiet":
                yield k,dict(before=previous.copy(),request=s,response=answer)
            else:yield k,None
            previous.append((s,answer))


def cards(d,i,name,items):
    rank={k:m for m,k in enumerate(sorted(items,key=lambda s:pin((i,s,"openhouse",name))),1)}
    pack="".join(json.dumps(dict(id=m,**items[k]),ensure_ascii=True)+"\n"for k,m in rank.items()).encode("ascii")
    path=d/(name+".jsonl")
    assert path.resolve()==path
    if not path.exists():
        with path.open("xb")as f:f.write(pack)
    assert path.read_bytes()==pack
    print("OPENHOUSE",i,name,len(rank),sha(path),flush=True)
    return rank,sha(path)


def gather(h,i):
    cfg={}
    old=known(i)
    books,tags={},{}
    items=({}, {})
    for a in ARMS:
        d=room(h,i,a)
        model=verify(d/"model.json")
        assert model["arm"]==a and model["seed"]==i and model["code"]==sha(Path(trial.__file__))
        assert model["fresh"]==fresh.audit()and model["earlier"]==trial.t.cases.audit()
        assert model["training"]==pin(verify(fit.workspace(h,i)/"check.json")["cfg"])
        assert (model["model"]==model["original"])==(a=="parent")
        if a=="pupil":
            assert model["original"]==cfg["parent"]["model"] and model["training"]==cfg["parent"]["training"]
            assert model["fit"]==sha(fit.workspace(h,i)/"step640.pt")
        cfg[a]=model
        for p in PANELS:
            side=int(p=="desk")
            for n in indices(p):
                v,w=[look(d,model,p,n,part)for part in ("exam","repeat")]
                assert v["proof"]==w["proof"]
                data=v["proof"]["data"]
                if a=="parent":trial.match(h,i,p,n,data)
                if p!="desk" and n%2:assert books[a,p,n-1][0]["proof"]["data"]["log"][:3]==data["log"][:3]
                for k,example in extract(i,p,n,data):
                    key="none"
                    if example is not None:
                        key=pin(example)
                        if key not in old[side]:assert items[side].setdefault(key,example)==example
                    tags[a,p,n,k]=key
                books[a,p,n]=v,w
    files=[cards(folder(h,i),i,q,x)for q,x in zip(("cards","stories"),items,strict=True)]
    return cfg,books,tags,old,files


if __name__=="__main__":
    setup()
    gather(Path(sys.argv[1]),int(sys.argv[2]))
