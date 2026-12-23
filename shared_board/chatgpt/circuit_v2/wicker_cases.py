"""WICKER. Direct language only. No synthetic answer is an input to the circuit."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_cases as f
from foreshadow_cases import root as c

SEED=9010473
TESTS=("common","novel","far","gaps","reverse")
ARMS=("links","pool","gru")
TRACES=(.08,.41,.72,.91)
WIDTH=26*len(TRACES)
EXTRA=(
    "The {a} brought the {x}. The {b} brought the {y}.",
    "The {a} brought along the {x}. The {b} brought along the {y}.",
    "The {a} has picked up the {x}. The {b} has picked up the {y}.",
    "The {a} is here with a {x}. The {b} is here with a {y}.",
    "The {a} has the {x}. The {b} is here with the {y}.",
    "The {a} came in with a {x}. The {b} has the {y}.",
    "The {a} took a spare {x}. The {b} took a spare {y}.",
    "The {a} has a spare {x}. The {b} has a {y}.")
GAPS=(
    "The {a} now holds the {x}. The {b} picked up a spare {y}.",
    "The {a} walked over carrying a {x}. The {b} carries a {y}.",
    "The {a} got the {x}. The {b} came with an old {y}.",
    "The {a} owns a little {x}. The {b} now has the {y}.")
REVERSE=(
    "The {x} belongs to the {a}. The {y} belongs to the {b}.",
    "The {x} is with the {a}. The {y} is with the {b}.")
ASK=("Write a rescue story with a name of your own choosing.",
     "Whose work should we rely on? Give the job.",
     "Name the tool that is useful.", "How will the people know? Give the signal.")


def sha(data):return hashlib.sha256(data).hexdigest()
def stamp(x):return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
def words(s):return re.findall("[a-z]+",s.lower())


def pulse(s):
    # This sensor can be updated one character at a time with a delimiter.
    levels=np.zeros((4,26),dtype=np.float32)
    r=np.asarray(TRACES,dtype=np.float32)
    gain=np.sqrt(1.-r*r)
    for char in s:
        levels*=r[:,None]
        levels[:,ord(char)-97]+=gain
    return levels.ravel()


def target(z):
    # Only the examiner and the loss use this triple. A working item fixes its signal here.
    return z["j"],z["d"],z["d"]


def deck(seed):
    assert seed in (1,2,3)
    r=random.Random(SEED+seed)
    for step in range(1024):
        items=[]
        for k in range(4):
            jobs,tools=f.original.pair_source(r)
            assert all(j//3!=t//3 for j in jobs for t in tools)
            shape=r.choice(f.FORMS)
            if k>=2:shape=(shape[0],r.choice(EXTRA),shape[2])
            question=r.choice(f.ASKS)[(step+k)%4]
            rows=[]
            for a,b in c.DIRECTIONS:
                x=c.descriptions(jobs,tools,a,b,shape)
                rows.append((x["setup"]+" "+question,target(x)))
            assert len({tuple(sorted(words(x)))for x,_ in rows})==1
            items.extend(rows)
        r.shuffle(items)
        yield items


def held(panel):
    assert panel in TESTS
    for j in range(24):
        jobs,tools=c.held()[j]
        assert all(a//3==b//3 for a in jobs for b in tools)
        rows=[]
        for d,(a,b)in enumerate(c.DIRECTIONS):
            if panel in f.MODES:z=f.scene(panel,j,d)
            else:
                extra=REVERSE if panel=="reverse"else GAPS
                shape=f.RESERVE[j%2]
                x=c.descriptions(jobs,tools,a,b,(shape[0],extra[j%len(extra)],shape[2]))
                z=dict(x,ask=ASK)
            rows.extend((z["setup"]+" "+s,target(z))for s in z["ask"])
        assert len(rows)==16
        for q in range(4):
            assert len({tuple(sorted(words(x)))for x,_ in rows[q::4]})==1
            assert len({z for _,z in rows[q::4]})==4
        yield rows


def prepare(batches):
    # Caching for speed only. A word index has no associated learned coefficient.
    groups=list(batches)
    assert all(len(x)==16 for x in groups)
    vocab=sorted({w for b in groups for x,_ in b for w in words(x)})
    code=dict(zip(vocab,range(1,len(vocab)+1)))
    table=np.vstack([np.zeros((1,WIDTH),np.float32),*[pulse(s)for s in vocab]])
    assert len({v.tobytes()for v in table})==len(table)
    packed=[]
    counts=Counter()
    for b in groups:
        x=[[code[w]for w in words(s)]for s,_ in b]
        lengths=np.array(list(map(len,x)),np.int64)
        counts.update(lengths.tolist())
        ids=np.zeros((16,max(lengths)),np.int64)
        for j,row in enumerate(x):ids[j,:len(row)]=row
        y=np.asarray([v for _,v in b],dtype=np.int64)
        packed.append((ids,lengths,y))
    return table,packed,dict(deck=stamp(groups),words=len(vocab),smallest=min(counts),longest=max(counts),
                     sequences=len(packed)*16,contacts=sum(k*v for k,v in counts.items()))
