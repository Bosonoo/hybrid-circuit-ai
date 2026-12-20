"""Attribute overlaps in first attempts to the 32 original streams.

Each generated word is marked once per group. Never concatenate separate
utterances. Only public hashes and counts are exported by pressrun_scores.
"""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_match import ARMS,SOURCES,lp,digest,drafts,recover,words,VOCAB
from spindle_pack import unpack
from book_train import store


def config(root,i,receipts):
    assert i in (1,2,3)
    checks={k:digest(Path(__file__).with_name(k+".py")) for k in
            ("pressrun","spindle_match","imprint","letterprint","spindle_pack")}
    checks.update({course:digest(root/("v2"+course+"data"+str(i))/"settings.json")
                   for course in SOURCES})
    return dict(seed=i,code=checks,answers=receipts,vocabulary=VOCAB,minimum=lp.K)


def merge(raw):
    return np.maximum.reduce(raw,axis=0)


def check_against(data,records,queries):
    assert len(records)==16 and data.shape==(16,sum(map(len,queries.values())))
    assert sorted(records)==list(range(16))
    start=0
    for k,tokens in queries.items():
        end=start+len(tokens)
        v=merge(data[:,start:end])
        assert not len(v) or int(v.max())<=len(tokens)
        assert not np.any((v>0)&(v<lp.K))
        assert np.all(v+np.arange(len(v))<=len(v))
        yield k,v
        start=end


def validate(root,i,source,data,rows,queries,receipts):
    earlier=root/("v2spindlematchafter"+str(i))/(source+".json")
    old=json.loads(earlier.read_bytes())
    assert old["plan"]["receipts"]==receipts and old["plan"]["seed"]==i
    assert old["plan"]["phase"]=="after"
    assert old["plan"]["source"]==digest(root/("v2"+source+"data"+str(i))/"stream.u16")
    assert old["total"]==sum(r["words"] for r in rows)
    assert old["turns"]==sum(r["turns"] for r in rows)
    assert set(old["rows"])==set(queries)
    for k,v in check_against(data,[r["index"] for r in rows],queries):
        assert v.tolist()==recover(old["rows"][k],len(v))
    return digest(earlier)


def split(root,i,source,queries,receipts,codec):
    base=root/("v2"+source+"data"+str(i))
    settings=json.loads((base/"settings.json").read_bytes())
    file=base/"stream.u16"
    assert settings["alphabet"]==VOCAB and settings["sha256"]==digest(file)
    assert settings["seed"]==i
    data=np.memmap(file,mode="r",dtype="<u2").reshape(16,-1)
    rows=[]
    records=[]
    for j,(label,line) in enumerate(zip(settings["lines"],data,strict=True)):
        blocks=(words(s) for _,s in unpack(line&4095,codec))
        hits,turns,n=lp.spans(queries,blocks)
        packed=[size for k in queries for size in hits[k]]
        assert 0<=min(packed)<=max(packed)<65536
        records.append(np.asarray(packed,dtype="<u2"))
        rows.append(dict(index=j,group=label,turns=turns,words=n,
                         sha256=sha256(line.tobytes()).hexdigest()))
        print(source,i,j,label,n,flush=True)
    table=np.stack(records)
    old=validate(root,i,source,table,rows,queries,receipts)
    return table,rows,old


def read(root,i,source,queries,receipts):
    base=root/("v2pressrun"+str(i))
    p=base/(source+".json")
    info=json.loads(p.read_bytes())
    data=base/(source+".npz")
    assert info["course"]==source and info["table"]==digest(data)
    assert info["plan"]==config(root,i,receipts)
    with np.load(data,allow_pickle=False) as d:
        m=d["hits"]
    assert m.dtype==np.dtype("<u2")
    p=validate(root,i,source,m,info["rows"],queries,receipts)
    assert info["compare"]==p
    return m,info


def build(root,i):
    from tokenizers import Tokenizer
    vocab=root/"v2books/edition1/alphabet.json"
    assert digest(vocab)==VOCAB
    codec=Tokenizer.from_file(str(vocab))
    queries,receipts=drafts(root,"after",i)
    assert len(queries)==len(ARMS)*24
    base=root/("v2pressrun"+str(i))
    base.mkdir(exist_ok=True)
    for source in SOURCES:
        p=base/(source+".json")
        if not p.exists():
            begin=time.monotonic()
            table,rows,old=split(root,i,source,queries,receipts,codec)
            tmp=io.BytesIO()
            np.savez_compressed(tmp,hits=table)
            data=p.with_suffix(".npz")
            if data.exists():
                assert data.read_bytes()==tmp.getvalue()
            else:
                with data.open("xb") as dst:
                    dst.write(tmp.getvalue())
            store(p,dict(plan=config(root,i,receipts),course=source,table=digest(data),
                         rows=rows,compare=old,seconds=time.monotonic()-begin))
        _,info=read(root,i,source,queries,receipts)
        print("verified",source,i,len(queries),round(info["seconds"],2),flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1]),int(sys.argv[2]))
