"""Independent accounting of the packed writing practice stream."""
from pathlib import Path
from collections import Counter
import sys
import json
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from book_pack import ALPHABET
from book_stream import CODE,ANSWER,Edition,digest,read
from books_data import ROOT,Tokenizer
from overlap_text import text_bytes
from scrap_cases import marker,cases
from book_cell import count,make
from book_pages import BANNED


def audit():
    print("development",marker())
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    assert digest(ROOT/"alphabet.json")==ALPHABET
    held={row[k].lower().encode() for row in cases() for k in ("write","wait","discuss","other","shade","who","interrupt","loaded")}
    # Intervening words and alternate orders are permitted. The exclusion
    # tests that this exact cast, colour and prop never appeared together.
    triples={(a.lower().encode(),b.encode(),c.encode()) for a,b,c in BANNED}
    pairs={}
    for person,shade,obj in triples:
        pairs.setdefault(person,[]).append((shade,obj))
    for group in ("salon","ballads","pages"):
        result=Counter()
        for j in range(2 if group=="ballads" else 3):
            name=f"{group}_{j:03d}"
            arr,sha=read(ROOT,name,ALPHABET)
            vocab=arr&CODE
            vision=(arr>>12)&7
            targets=arr&ANSWER
            assert not ((targets>0)&(vocab<3)).any()
            assert not ((vocab==7)&(targets>0)).any()
            result.update(tokens=len(arr),visits=int((arr==0).sum()),
                          proposals=int((targets>0).sum()),lamps=int((vision>0).sum()),
                          observations=int((vocab==7).sum())//2)
            raw=text_bytes(arr,codec)
            for sentence in raw.split(b"\0"):
                if not sentence:
                    continue
                if sentence.strip() in held:
                    result["held"]+=1
                if group=="pages":
                    words=set(re.findall(rb"[a-z]+",sentence))
                    if any(b in words and c in words for a in pairs.keys() & words for b,c in pairs[a]):
                        result["triples"]+=1
        print(group,dict(result),flush=True)
        assert result["held"]==0 and result["triples"]==0
    edition=Edition(ROOT,"cpu",1,(3,2,3),pad=True,bookmark=True,scrap=True)
    print("data",edition.mark,edition.shares)
    for size in ("small","medium"):
        for k in ("pad","scrapbook","mingle"):
            net=make(k,size,False)
            print(size,k,count(net),sum(v.numel() for part in net.initial(1) for v in part))


if __name__=="__main__":
    torch.set_num_threads(1)
    audit()
