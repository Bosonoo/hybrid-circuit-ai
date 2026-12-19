"""Verify the active numerical lessons, including reserved phrases after decoding."""
from collections import Counter
from pathlib import Path
import re
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_mix import ROOT,Tokenizer
from book_stream import read,digest
from overlap_text import text_bytes
from vellum_cases import excluded
from book_cast import SKIP
from book_cases import LONG,speech


def survey():
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    names,items=excluded()
    names=names|SKIP|{"moss","eve"}
    words=re.compile(rb"\b(?:"+b"|".join(sorted(w.encode() for w in names))+rb")\b")
    items=items|{" ".join(re.findall("[a-z0-9]+",q.lower())) for q in speech()+[LONG]}
    observed=0
    for key,parts in (("castclean",3),("ballads",2),("salon",3)):
        counts=Counter()
        totals=Counter()
        for i in range(parts):
            tag=f"{key}_{i:03d}"
            x,_=read(ROOT,tag,digest(ROOT/"alphabet.json"))
            raw=text_bytes(x,codec)
            counts.update(words.findall(raw))
            for q in items:
                if q.encode() in raw:
                    raise ValueError("reserved text in "+tag)
            if any(item in raw for item in (b"brass bell",b"linny",b"pipton")):
                raise ValueError("reserved motif in "+tag)
            m=json.loads((ROOT/(tag+".json")).read_text())
            totals.update(m["stats"])
            observed+=len(x)
            totals["visits"]+=m["documents"]
            totals["tokens"]+=len(x)
        print(key,dict(totals),counts,flush=True)
        if counts:
            raise ValueError("reserved name")
    return observed


if __name__=="__main__":
    print(survey())
