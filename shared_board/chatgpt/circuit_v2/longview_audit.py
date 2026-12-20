"""Pre-response lock. Only indices and counts leave the private data root."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from longview_cases import identity,scenes,marks
from tokenizers import Tokenizer

STEPS=4096
BATCH,TICKS=16,256
SPAN=STEPS*TICKS+1
ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
NAMES={s["name"].lower() for s in scenes()}
NAME=re.compile(r"(?i)\b(?:"+"|".join(sorted(NAMES))+r")\b")
HELD={" ".join(s.casefold().split()) for s in marks()}
CODE=4095
COURSES={"orchard":10240,"hinge":4096,"refrain":5120}


def sha(f):
    with f.open("rb") as g:
        h=sha256()
        for v in iter(lambda:g.read(1<<20),b""):
            h.update(v)
        return h.hexdigest()


def sources():
    return {k:sha(Path(__file__).with_name(k+".py")) for k in
            ("longview_cases","longview_audit","refrain_cases","spindle_cases")}


def normalized(s):
    return " ".join(s.casefold().split())


def holdout(x,tok):
    count=Counter()
    for seq in x:
        low=np.bitwise_and(seq,CODE)
        boundary=np.flatnonzero(low<8)
        assert boundary[0]==0
        for p,q in zip(boundary,np.append(boundary[1:],len(low)),strict=True):
            if q==p+1:
                continue
            string=tok.decode((low[p+1:q].astype(np.int32)-8).tolist())
            text=normalized(string)
            count["parts"]+=1
            count["names"]+=int(bool(NAME.search(text)))
            count["phrases"]+=int(text in HELD)
    return dict(fragments=count["parts"],names=count["names"],phrases=count["phrases"])


def read(root,i,k):
    d=root/("v2"+k+"data"+str(i))
    path=d/"stream.u16"
    settings=d/"settings.json"
    cfg=json.loads(settings.read_bytes())
    assert cfg["seed"]==i and cfg["alphabet"]==ALPHABET and cfg["sha256"]==sha(path)
    assert (cfg["steps"],cfg["ticks"],cfg["batch"])==(COURSES[k],TICKS,BATCH)
    x=np.memmap(path,dtype="<u2",mode="r").reshape(BATCH,COURSES[k]*TICKS+1)
    return x,dict(source=cfg["sha256"],settings=sha(settings),steps=cfg["steps"])


def combine(root,i):
    x,c=read(root,i,"orchard")
    y,d=read(root,i,"hinge")
    out=x[:,:SPAN].copy()
    for j in range(BATCH):
        if j not in (3,6,7):
            assert np.array_equal(out[j],y[j])
    out[6:8]=y[6:8]
    assert np.all(out[:,0]==0) and not np.any((out&CODE)==7)
    digests=[sha256(row.tobytes()).hexdigest() for row in out]
    proof=dict(seed=i,data=sha256(out.tobytes()).hexdigest(),rows=digests,steps=STEPS,batch=BATCH,
               ticks=TICKS,oracle=identity(),code=sources(),alphabet=ALPHABET,
               orchard=c["source"],hinge=d["source"])
    return out,proof


def checked(root,i):
    lock=root/("v2longviewaudit"+str(i))/"settings.json"
    m=json.loads(lock.read_bytes())
    x,cfg=combine(root,i)
    assert m["active"]==cfg and all(v["names"]==v["phrases"]==0 for v in m["courses"].values())
    assert set(m["courses"])==set(COURSES)
    return x,cfg,sha(lock)


def audit(root,i):
    a=root/"v2books/edition1/alphabet.json"
    assert sha(a)==ALPHABET
    t=Tokenizer.from_file(str(a))
    started=time.monotonic()
    checks={}
    for k in COURSES:
        x,cfg=read(root,i,k)
        checks[k]=dict(**cfg,**holdout(x,t))
        print(i,k,checks[k]["fragments"],checks[k]["names"],checks[k]["phrases"],flush=True)
        assert checks[k]["names"]==checks[k]["phrases"]==0
    out,proof=combine(root,i)
    assert len(NAMES)==12 and len(HELD)==28
    doc=dict(active=proof,courses=checks,names=len(NAMES),requests=len(HELD))
    folder=root/("v2longviewaudit"+str(i))
    folder.mkdir(exist_ok=True)
    lock=folder/"settings.json"
    if lock.is_file():
        assert json.loads(lock.read_bytes())==doc
    else:
        with lock.open("x",encoding="utf8") as f:
            json.dump(doc,f,sort_keys=True)
    print(i,proof["oracle"],proof["data"],sha(lock),round(time.monotonic()-started,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seeds",type=int,nargs="*",choices=(1,2,3),default=None)
    args=cli.parse_args()
    for number in args.seeds or (1,2,3):
        audit(args.root,number)
