"""Check a test cutoff using private, integrity-checked practice inventories."""
from collections import Counter
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
from keel_cases import PEOPLE,DURATIONS,ASIDE,MORE,samples,stamp
from vocabulary_audit import occurrences
from overlap_text import HOME,GROUPS,ROOT,digest
from book_pack import ALPHABET

FROZEN="8f25dbdf75f384f8eaca280a05325cc01d0ba2c0ebfdafc3fe0b0987e7afb483"


def check(include_new=False):
    assert FROZEN==stamp()
    assert len(PEOPLE)==len(set(PEOPLE))==128
    assert digest(ROOT/"alphabet.json")==ALPHABET
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    assert [len(codec.encode(x).ids) for x in (ASIDE,MORE)]==[69,92]
    for item in DURATIONS:
        for i,row in enumerate(samples(item)):
            assert row["side"]==i%2 and row["index"]==i//2
            if i%2:
                assert row["target"]==prior["target"][::-1]
                assert row["prompt"][2:]==prior["prompt"][2:]
                assert row["questions"]==prior["questions"]
            prior=row
    sources=["chat","fiction","salon","fables"]
    if include_new:
        sources.append("moorings")
    total=0
    for group in sources:
        hits=Counter()
        for k in range(GROUPS[group]):
            name=f"{group}_{k:03d}"
            folder=HOME/name
            meta=json.loads((folder/"manifest.json").read_bytes())
            assert meta["alphabet"]==ALPHABET and digest(ROOT/(name+".u16"))==meta["input"]
            raw=(folder/"words").read_bytes()
            assert hashlib.sha256(raw).hexdigest()==meta["files"]["words"]
            raw=b" "+raw
            for index,person in enumerate(PEOPLE):
                if (n:=occurrences(raw,person)):
                    hits[index]+=n
        print(group,dict(hits),flush=True)
        total+=sum(hits.values())
    print("64 histories per delay",FROZEN,"incidental hits",total)
    if total:
        raise ValueError("review name collisions before training")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--new",action="store_true")
    check(p.parse_args().new)
