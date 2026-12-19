"""Exact reuse audit outside the model, restricted to private practice shards.

The on-disk structure shortlists possible shared twelve-word spans. Every
candidate match is verified in normalized word bytes. No inference code reads it.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import argparse
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from book_pack import ALPHABET
from book_stream import read,CODE,digest
from books_data import ROOT,Tokenizer

SIZE=12
PRIME=np.uint64(16777619)
WORD=re.compile(rb"[a-z]+|\x00")
TOKEN=re.compile(rb"[a-z]+")
HOME=ROOT.parent/"reuse12"
GROUPS={"chat":26,"fiction":25,"discussion":3,"library":3,"changes":3,
        "discuss":1,"chapters":1,"switch":1,"practice":1,"inkpad":1,"bookmarks":1,"facing":1,
        "dialogues":2,"novellas":1,"counterfacts":3,"castclean":3,"salon":3,"ballads":2,"voices":3,"pages":3,"paths":3,
        "rivals":3,"fables":3,"situations":3,"dispatch":3,"moorings":3,"volumes":2,"errands":3}


@lru_cache(100000)
def contact(word):
    return int.from_bytes(hashlib.blake2b(word,digest_size=8).digest(),"little")


def symbols(terms):
    n=len(terms)
    values=np.fromiter(map(contact,terms),dtype=np.uint64,count=n)
    m=max(0,n-SIZE+1)
    index=values[:m].copy()
    for j in range(1,SIZE):
        index*=PRIME
        index+=values[j:j+m]
    return index


def text_bytes(data,codec):
    # ByteLevel preserves plain ASCII. Non-ASCII fragments, including partial
    # UTF-8 at single contact boundaries, always delimit ASCII word runs.
    vocab=[b"\x00"]*8+[codec.decode([k]).encode().lower().replace(b"\x00",b" ")
                       for k in range(codec.get_vocab_size())]
    assert len(vocab)==4096
    step=100000
    return b"".join(b"".join(vocab[k] for k in (data[i:i+step]&CODE).tolist())
                    for i in range(0,len(data),step))


def normalized(raw):
    return WORD.findall(raw.lower())


def build(raw):
    terms=normalized(raw)
    text=b" ".join(terms)+b" "
    offsets=np.fromiter((len(w)+1 for w in terms),dtype=np.uint32,count=len(terms))
    assert len(text)<2**32
    if len(offsets)>0:
        start=np.cumsum(offsets,dtype=np.uint32)-offsets
        assert int(start[-1])+len(terms[-1])+1==len(text)
    else:
        start=offsets
    table=symbols(terms)
    ids=np.argsort(table)
    return text,table[ids],start[ids]


def write(name,codec):
    folder=HOME/name
    checksum=digest(ROOT/(name+".u16"))
    if (folder/"manifest.json").exists():
        m=inspect(folder)
        assert m["input"]==checksum
        return
    a,mark=read(ROOT,name,ALPHABET)
    assert checksum==mark
    folder.mkdir(parents=True,exist_ok=True)
    text,keys,where=build(text_bytes(a,codec))
    proof={}
    # Only derived private scratch data. A partially written file is never
    # accepted as evidence in a query.
    for suffix,b in (("words",text),("keys",keys.astype("<u8",copy=False)),("locations",where.astype("<u4",copy=False))):
        path=folder/suffix
        if path.exists():
            if path.is_symlink() or digest(path)!=hashlib.sha256(b).hexdigest():
                raise ValueError("partial audit shard")
        else:
            with path.open("xb") as f:
                f.write(b)
        proof[suffix]=digest(path)
    info=dict(input=mark,alphabet=ALPHABET,entries=len(keys),files=proof)
    with (folder/"manifest.json").open("x") as f:
        json.dump(info,f)
    print(name,len(a),len(keys),flush=True)


def inspect(folder):
    metadata=json.loads((folder/"manifest.json").read_bytes())
    assert metadata["alphabet"]==ALPHABET
    assert set(metadata["files"])=={"words","keys","locations"}
    assert all(digest(folder/k)==v for k,v in metadata["files"].items())
    assert metadata["input"]==json.loads((ROOT/(folder.name+".json")).read_bytes())["sha256"]
    return metadata


def opened(name):
    folder=HOME/name
    m=inspect(folder)
    keys=np.memmap(folder/"keys",dtype="<u8",mode="r")
    loc=np.memmap(folder/"locations",dtype="<u4",mode="r")
    assert len(keys)==len(loc)==m["entries"]
    return (folder/"words").read_bytes(),keys,loc


def matches(terms,aux,query=None):
    text,keys,loc=aux
    q=symbols(terms) if query is None else query
    a,b=np.searchsorted(keys,q),np.searchsorted(keys,q,side="right")
    spans=[]
    through=0
    for i in np.flatnonzero(b>a).tolist():
        # Do not skip overlapping windows, which may start a longer match
        # with a different source passage.
        if i+SIZE>len(terms):
            raise ValueError("window")
        seed=b" ".join(terms[i:i+SIZE])+b" "
        best=0
        for off in loc[a[i]:b[i]].tolist():
            if not text.startswith(seed,off):
                continue
            pos=off+len(seed)
            j=i+SIZE
            while j<len(terms) and text.startswith(terms[j]+b" ",pos):
                pos+=len(terms[j])+1
                j+=1
            best=max(best,j)
            if j==len(terms):
                break
        if best>through:
            spans.append([i,best])
            through=best
    return spans


def index(names):
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    for group in names:
        for i in range(GROUPS[group]):
            write(f"{group}_{i:03d}",codec)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("groups",nargs="+",choices=GROUPS)
    index(cli.parse_args().groups)
