"""Check the earned exposure claim for complete held words in both recent courses."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store
from ligature_cases import NAMES,NEW,invented,lock,inspect
from quarto_audit import sha,normalized,read,ALPHABET,CODE

INVENTED=re.compile(r"(?i)\b(?:"+"|".join(NAMES)+r")\b")
PHRASES={normalized(r["text"]) for k in NEW for r in invented(k)}
COURSES=("refrain","spindle")


def holdout(x,tok):
    count=Counter()
    for seq in x:
        low=np.bitwise_and(seq,CODE)
        boundary=np.flatnonzero(low<8)
        assert boundary[0]==0
        for p,q in zip(boundary,np.append(boundary[1:],len(low)),strict=True):
            if q==p+1:
                continue
            text=normalized(tok.decode((low[p+1:q].astype(np.int32)-8).tolist()))
            count["parts"]+=1
            count["names"]+=int(bool(INVENTED.search(text)))
            count["phrases"]+=int(text in PHRASES)
    return dict(fragments=count["parts"],names=count["names"],phrases=count["phrases"])


def setup(i,k,raw,parts):
    return dict(seed=i,course=k,raw=raw,alphabet=ALPHABET,case=lock(),
                pieces=parts,code={n:sha(Path(__file__).with_name(n+".py"))
                                  for n in ("quarto_audit","ligature_cases","ligature_audit")})


def audit(root,check=False):
    p=root/"v2books/edition1/alphabet.json"
    assert sha(p)==ALPHABET and len(PHRASES)==24
    tok=Tokenizer.from_file(str(p))
    parts=inspect(tok)
    print(lock(),parts,flush=True)
    folder=root/"v2ligatureaudit"
    if not check:
        folder.mkdir(exist_ok=True)
    answer={}
    for i in (1,2,3):
        for k in COURSES:
            data,raw=read(root,i,k)
            stamp=setup(i,k,raw,parts)
            out=folder/(k+str(i)+".json")
            if not check and not out.exists():
                start=time.monotonic()
                report=holdout(data,tok)
                store(out,dict(setup=stamp,**report,seconds=time.monotonic()-start))
            t=json.loads(out.read_bytes())
            assert t["setup"]==stamp and t["fragments"]>0
            print(i,k,t["fragments"],t["names"],t["phrases"],round(t["seconds"],1),flush=True)
            assert not t["names"] and not t["phrases"]
            answer[k+str(i)]=sha(out)
    return answer


if __name__=="__main__":
    audit(Path(sys.argv[1]))
