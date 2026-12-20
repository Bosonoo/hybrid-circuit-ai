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
from quarto_cases import subjects,ALL,ask,lock
from book_train import store
from tokenizers import Tokenizer

BATCH,TICKS=16,256
ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
NAMES={s["name"].lower() for s in subjects()}
NAME=re.compile(r"(?i)\b(?:"+"|".join(sorted(NAMES))+r")\b")
HELD={" ".join(s.casefold().split()) for d in subjects() for k in ALL for s in [ask(d,k)["prompt"]]}
CODE=4095
COURSES={"orchard":10240,"spindle":10240,"refrain":5120}


def sha(f):
    with f.open("rb") as g:
        h=sha256()
        for v in iter(lambda:g.read(1<<20),b""):
            h.update(v)
        return h.hexdigest()


def sources():
    return {k:sha(Path(__file__).with_name(k+".py")) for k in
            ("quarto_cases","quarto_audit","refrain_cases","spindle_cases")}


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


LOCK="3a4617586d238785241e8df325d03041650f494bf064fa6e4eec15ebf0e30085"


def stamp(root,i,k,raw):
    return dict(seed=i,course=k,raw=raw,alphabet=ALPHABET,case=LOCK,code=sources(),
                leads=len(NAMES),distinct=len(HELD))


def verify(root):
    assert LOCK==lock()
    alpha=root/"v2books/edition1/alphabet.json"
    assert sha(alpha)==ALPHABET
    tok=Tokenizer.from_file(str(alpha))
    folder=root/"v2quartoaudit"
    folder.mkdir(exist_ok=True)
    for i in (1,2,3):
        for k in COURSES:
            data,raw=read(root,i,k)
            setup=stamp(root,i,k,raw)
            out=folder/(k+str(i)+".json")
            if not out.exists():
                start=time.monotonic()
                report=holdout(data,tok)
                store(out,dict(setup=setup,**report,seconds=time.monotonic()-start))
            t=json.loads(out.read_bytes())
            assert t["setup"]==setup and t["fragments"]>0
            print(i,k,t["fragments"],t["names"],t["phrases"],round(t["seconds"],1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
