"""PARCHMENT. Fixed owner screens and teacher context outside the actor."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent))
from earmarkr_cases import (course,draws,fresh,bank,sig,ALPHABET,OBJECTS,FORMS,EXTRA,
                            CONTINUE,NEXT,ANSWER,CANCEL,CHAT,STOP)
from coda_cases import ASIDE,UPDATE,ENDS
from earmark_cases import NEW,TEACH

SEED=7591831
LESSONS=64
UPDATES=512
BATCH=32
FEE=.05
PHASES=("intact","neutral","aside","change")
KINDS=("signal","context","shuffled")
READERS=("base",*KINDS,"cross")
PANELS=("original","additional","fresh")
NEW_BEGIN=("Please start a story. {n} came across something.",
           "Tell how {n} discovered something. First line only.",
           "In our story {n} finds something. Write the opening.",
           "Write line one of a tale. {n} has found something.")
NEW_NEXT=("Please write the next sentence.",
          "Continue this story with one more line.",
          "What happened then? Add one line.",
          "Write the next part of the tale.")


def plan(i):
    g=np.random.default_rng(SEED+997*i)
    n=LESSONS*len(PHASES)
    picks=np.stack([g.permutation(n) for _ in range(UPDATES*BATCH//n)]).astype("<i8")
    assert np.all(np.bincount(picks.flatten())==64)
    return picks.reshape(UPDATES,BATCH)


def stream(panel,i,j):
    if panel=="fresh":
        return SEED+100000*i+11*j
    return draws(i,j+(16 if panel=="additional" else 0))[j%2]


def lessons(train):
    # Take one of four equally acceptable previous discoveries per opening.
    rows=[]
    for j in range(LESSONS):
        obj=(j+j//4)%4
        (start,_,text,_),(ask,_,next_text,_)=train[4*j+obj]
        name=text.split(" ")[0]
        assert next_text==name+ENDS[obj] and text==name+" found the "+OBJECTS[obj]+"."
        other=train[4*(j^17)][0][2].split(" ")[0]
        dst=(obj+1+j%3)%4
        assert name!=other and dst!=obj
        arg=dict(x=other,d=OBJECTS[dst])
        rows.append(dict(index=2*j,salt=SEED+113,hero=name,write=start,check=ask,
             changed=other,second=dst,aside=ASIDE[0][j%4].format(**arg),
             change=UPDATE[0][(j//4)%4].format(**arg),quiet=STOP[0][j%4],
             read=CHAT[0][j%4],given=text,choice=obj))
    assert len({x["hero"] for x in rows})==LESSONS
    assert all(sum(x["choice"]==i for x in rows)==16 for i in range(4))
    return rows


def sheets(h):
    train,old,second,earlier=course(h)
    path=h/"v2books"/"edition1"/"alphabet.json"
    assert sha256(path.read_bytes()).hexdigest()==ALPHABET
    names=bank(fresh(203000)[199000:],Tokenizer.from_file(str(path)),32)
    assert not set(names)&({x["hero"] for x in old+second}|{z[0][2].split(" ")[0] for z in train})
    assert not set(NEW_BEGIN)&set(FORMS+EXTRA+NEW+TEACH)
    assert not set(NEW_NEXT)&set(NEXT[0]+NEXT[1]+CONTINUE)
    freshset=[]
    for j,n in enumerate(names):
        opening=(FORMS[4:]+NEW_BEGIN)[j%8]
        prompt=opening.format(n=n,s="something")
        changed=names[j^8]
        k=(j+j//8+1)%4
        args=dict(x=changed,d=OBJECTS[k])
        index=(j+j//8)%4
        freshset.append(dict(index=2*j,hero=n,salt=SEED+915,write=prompt,
          changed=changed,second=k,aside=ASIDE[1][j%2].format(**args),
          change=UPDATE[1][(j//2)%2].format(**args),check=NEW_NEXT[index],
          read=ANSWER[j%2],quiet=CANCEL[(j//2)%2]))
    assert len(set((r["write"].replace(r["hero"],"{}"),r["check"]) for r in freshset))==32
    drills=lessons(train)
    for r in drills+old+second+freshset:
        assert all(1<=len(t)<=68 and t.isascii() for t in r.values() if type(t)==str)
    panels=dict(zip(PANELS,(old,second,freshset),strict=True))
    key=dict(data=sig([drills,panels]),parent=earlier,
           sequence=sig([[[stream(p,i,j) for j in range(len(items))] for p,items in panels.items()]
                       for i in (1,2,3)]),
           teach=sig([[(SEED+101*j+i) for j in range(LESSONS)] for i in (1,2,3)]),
           visits=PHASES,arms=READERS,order=[sha256(plan(i).tobytes()).hexdigest() for i in (1,2,3)])
    return drills,panels,sig(key)


if __name__=="__main__":
    print(sheets(Path(sys.argv[1]))[-1])
