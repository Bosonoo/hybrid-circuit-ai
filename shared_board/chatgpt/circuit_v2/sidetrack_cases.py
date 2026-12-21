"""SIDETRACK. Two frozen sets. This module belongs to the examiner alone."""
from pathlib import Path
import sys
import hashlib
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
from parchment_cases import (sheets,NEW_BEGIN,NEW_NEXT,FORMS,TEACH,EXTRA,ASIDE,UPDATE,bank,fresh,
                              ALPHABET,sig,OBJECTS,ENDS)

SALT=6405133
COUNT=32
REPLAY=(0,11,17,30)
NEW=("Set up my story. {n} has discovered something.",
     "Write an opening where {n} discovers something.",
     "Start by showing how {n} found something.",
     "Begin with {n} coming across something. One line.")
SETS=("earlier","new")
EVENTS=("now","pause","aside","change")
VARIANTS=("original","carry","neutral")
POLICIES=("base","signal","context","cross")
GAP="Please wait. No writing."
VIEWS=("own","exchange","blank")


def partner(j):
    # Same follow-up wording and same condition, another opening.
    return (j//8)*8+((j+4)%8)


def material(root):
    train,held,stamp=sheets(root)
    old=held["fresh"]
    path=root/"v2books"/"edition1"/"alphabet.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ALPHABET
    unique=bank(fresh(223000)[220000:],Tokenizer.from_file(str(path)),COUNT)
    assert not set(unique)&({x["hero"] for item in held.values() for x in item}|{x["hero"] for x in train})
    assert not set(NEW)&set(FORMS+TEACH+NEW_BEGIN+EXTRA)
    pairs=[]
    for j,hero in enumerate(unique):
        given=unique[j^16]
        k=(1+j+j//8)%4
        a=dict(x=given,d=OBJECTS[k])
        pairs.append(dict(index=j*2,salt=SALT,write=(NEW_BEGIN+NEW)[j%8].format(n=hero),
            hero=hero,check=NEW_NEXT[(j+j//8)%4],changed=given,second=k,
            aside=ASIDE[1][(j+j//8)%2].format(**a),change=UPDATE[1][(j//8+j//2)%2].format(**a)))
    for rows in (old,pairs):
        assert len(rows)==COUNT
        for j,r in enumerate(rows):
            assert r["check"]==rows[partner(j)]["check"] and r["hero"]!=rows[partner(j)]["hero"]
            assert partner(partner(j))==j
            assert all(r[q].isascii() and len(r[q])<=68 for q in ("write","check","aside","change"))
            for key in ("aside","change"):
                def hide(x):
                    return x[key].replace(x["changed"],"<p>").replace(OBJECTS[x["second"]],"<d>")
                assert hide(r)==hide(rows[partner(j)])
            assert r["hero"]!=r["changed"] and "something" in r["write"]
    panels=dict(zip(SETS,(old,pairs)))
    return panels,dict(legacy=stamp,course=sig([panels,GAP,OBJECTS,ENDS]),orders=sig([EVENTS,VARIANTS,
               POLICIES,REPLAY,VIEWS,SALT,[partner(j) for j in range(COUNT)]]))


if __name__=="__main__":
    x,y=material(Path(sys.argv[1]))
    print(y,sig(y))
