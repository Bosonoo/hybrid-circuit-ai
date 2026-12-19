"""Audit the packed choice practice, separated from every policy call."""
from collections import Counter
from pathlib import Path
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_voicework import BLOCK,PAIR,ROOT,Tokenizer,key
from book_salon import HELD
from book_cast import SKIP
import numpy as np
from book_pack import ALPHABET
from book_stream import read,CODE,ANSWER,digest
from overlap_text import text_bytes
from vellum_cases import excluded


def audit():
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    assert digest(ROOT/"alphabet.json")==ALPHABET
    pending=set(BLOCK)|HELD|excluded()[1]
    reserve=excluded()[0]|SKIP|{"moss","eve"}
    total=Counter()
    for stem in ("salon","ballads","voices"):
        checks=Counter()
        for j in range(2 if stem=="ballads" else 3):
            name=f"{stem}_{j:03d}"
            data,_=read(ROOT,name,ALPHABET)
            ids=data&CODE
            obs=(data&ANSWER)!=0
            assert not (obs&(ids<3)).any()
            assert not ((ids>=4)&(ids<8)).any()
            raw=text_bytes(data,codec)
            if re.search(rb"\b(?:"+b"|".join(sorted(t.encode() for t in reserve))+rb")\b",raw):
                raise ValueError("reserved name")
            # Inspect original role boundaries, including punctuation and case variants.
            for sentence in raw.split(b"\0"):
                if not sentence:
                    continue
                if key(sentence.decode("utf8",errors="replace")) in pending:
                    checks["exact"]+=1
                if stem=="voices":
                    words=set(re.findall("[a-z]+",sentence.decode("utf8",errors="replace")))
                    if any(a<=words for a in PAIR):
                        checks["response_pair"]+=1
                checks["sentences"]+=1
            manifest=json.loads((ROOT/(name+".json")).read_text(encoding="utf8"))
            checks["visits"]+=manifest["documents"]
            checks["tokens"]+=len(data)
            if stem=="voices":
                total.update(manifest["stats"])
        print(stem,dict(checks),flush=True)
        if checks["exact"] or checks["response_pair"]:
            raise ValueError("practice collision")
    print("voices",dict(total),flush=True)


if __name__=="__main__":
    audit()
