"""Check exact standalone spellings within a private set of practice shards."""
from pathlib import Path
from collections import Counter
import argparse
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_spell import groups
from book_pack import ALPHABET
from book_stream import read,CODE,digest
from books_data import ROOT,Tokenizer
import checkpoint


def count(name,codec):
    data,m=read(ROOT,name,ALPHABET)
    novel={x for _,f,y,z in groups() for x in (y,z)}
    lower={x.lower() for x in novel}
    assert len(novel)==len(lower)==128
    space=codec.encode(" ").ids[0]
    patt=re.compile(r"[A-Za-z]+")
    words,small=set(),set()
    for i in range(0,len(data),150000):
        # Six-letter target. Overlap protects boundary words. Reject partial
        # words at an artificial cut, then test them in the adjoining chunk.
        ids=data[max(i-50,0):i+150050]&CODE
        text=codec.decode([(int(k)-8 if k>=8 else space) for k in ids.tolist()])
        for hit in patt.finditer(text):
            if hit.start()==0 and i>0 or hit.end()==len(text) and i+150050<len(data):
                continue
            word=hit[0]
            if word in novel:
                words.add(word)
            if word.lower() in lower:
                small.add(word.lower())
    return dict(part=name,exact=sorted(words),fold=sorted(small),tokens=len(data),
                checksum=digest(ROOT/(name+".u16")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--groups",nargs="+",choices=["discussion","library","changes","discuss","chapters","practice"],
                   default=["discussion","library","changes"])
    p.add_argument("--number",type=int,choices=(1,3),default=3)
    args=p.parse_args()
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    out=checkpoint.private(args.name)
    if out.exists():
        raise FileExistsError("existing test")
    results=[]
    for group in args.groups:
        for i in range(args.number):
            r=count(f"{group}_{i:03d}",codec)
            results.append(r)
            print(r["part"],len(r["exact"]),len(r["fold"]),flush=True)
    out.mkdir(exist_ok=False)
    with (out/"result.json").open("x") as f:
        json.dump(results,f,allow_nan=False)
