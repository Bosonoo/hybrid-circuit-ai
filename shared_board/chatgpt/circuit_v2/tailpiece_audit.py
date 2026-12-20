"""No fitting. Bound the transfer vocabulary using only earlier practice streams."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys
import argparse
import re
import time
import json
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tailpiece_cases import audit_deck,check,pieces,signature,stories,COUNT,AUDIT,normalize

LOCK="7551f85acb6081d120e46f5f875492c3ca2f7d352d923ade138ed549f6beedb5"
ALPHA="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
SIZES={"refrain":5120,"spindle":10240,"orchard":10240}


def digest(path):
    import hashlib
    with path.open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()


def index(root):
    t=root/"v2books"/"edition1"/"alphabet.json"
    assert digest(t)==ALPHA
    codec=Tokenizer.from_file(str(t))
    assert check(codec)==LOCK
    pool,forms=audit_deck(codec)
    return codec,pool,forms


def write(f,v):
    temp=f.with_suffix(".pending")
    if f.exists():
        assert json.loads(f.read_bytes())==v
        return
    with temp.open("x",encoding="utf8") as fp:
        json.dump(v,fp,sort_keys=True,allow_nan=False)
    temp.replace(f)


def scan(path,codec,pool,forms,n):
    raw=np.memmap(path,mode="r",dtype="<u2").reshape(16,256*n+1)
    terms={s.lower():j for j,v in enumerate(pool) for s in v}
    counts=Counter()
    @lru_cache(maxsize=16384)
    def analyse(part):
        values=np.frombuffer(part,dtype="<u2").astype(np.int32)-8
        msg=normalize(codec.decode(values.tolist()))
        hits={terms[z] for z in re.findall(r"[a-z]+",msg) if z in terms}
        return tuple(sorted(hits)),int(msg in forms)
    phrases=total=0
    for series in raw:
        low=np.bitwise_and(series,4095)
        edges=np.flatnonzero(low<8)
        assert edges[0]==0
        for j,k in zip(edges,np.append(edges[1:],len(low)),strict=True):
            if k<=j+1:
                continue
            hits,match=analyse(low[j+1:k].tobytes())
            total+=1
            phrases+=match
            counts.update(hits)
    return dict(parts=total,phrases=phrases,hits=[counts[j] for j in range(len(pool))])


def tag(root,i,course):
    folder=root/("v2"+course+"data"+str(i))
    cfg=json.loads((folder/"settings.json").read_bytes())
    assert cfg["seed"]==i and cfg["alphabet"]==ALPHA
    assert (cfg["batch"],cfg["ticks"],cfg["steps"])==(16,256,SIZES[course])
    return dict(seed=i,course=course,raw=cfg["sha256"],settings=digest(folder/"settings.json"),
                alphabet=ALPHA,forms=LOCK,code=digest(Path(__file__)),
                generator=digest(Path(__file__).with_name("tailpiece_cases.py")))


def freeze(root):
    from functools import reduce
    dest=root/"v2tailpieceaudit"
    _,pool,_=index(root)
    mask=set(range(AUDIT))
    records=[]
    for i in (1,2,3):
        for k in SIZES:
            p=dest/(k+str(i)+".json")
            d=json.loads(p.read_bytes())
            assert d["settings"]==tag(root,i,k)
            old=json.loads((root/"v2quartoaudit"/p.name).read_bytes())
            assert d["parts"]==old["fragments"] and d["phrases"]==0
            assert len(d["hits"])==AUDIT
            mask.difference_update(j for j,t in enumerate(d["hits"]) if t)
            records.append(digest(p))
    chosen=sorted(mask)[:COUNT]
    assert len(chosen)==COUNT
    result=dict(settings=records,indices=chosen,
                examples=signature(list(stories([pool[j] for j in chosen]))))
    return result,[pool[j] for j in chosen]


def run(root):
    dest=root/"v2tailpieceaudit"
    dest.mkdir(exist_ok=True)
    tok,pool,forms=index(root)
    for i in (1,2,3):
        for k in SIZES:
            meta=tag(root,i,k)
            src=root/("v2"+k+"data"+str(i))/"stream.u16"
            assert digest(src)==meta["raw"]
            out=dest/(k+str(i)+".json")
            if not out.exists():
                mark=time.monotonic()
                found=scan(src,tok,pool,forms,SIZES[k])
                write(out,dict(settings=meta,**found,seconds=time.monotonic()-mark))
            evidence=json.loads(out.read_bytes())
            assert evidence["settings"]==meta
            print(i,k,evidence["parts"],evidence["phrases"],sum(evidence["hits"]),
                  round(evidence["seconds"],1),flush=True)
    verified,_=freeze(root)
    write(dest/"result.json",verified)
    print(verified["indices"],verified["examples"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
