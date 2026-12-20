"""JOTR changes only notebook spelling exposure. Keep the rehearsal half byte for byte."""
from hashlib import sha256
from collections import Counter
from pathlib import Path
import json
import random
import string
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from jot_lessons import (row, STEPS, BATCH, TICKS, SOURCE, COLOUR, NOTES, THING, ANSWER, CODE, digest,
                         OPEN, EDIT, NEGATIVE, CONFIRM, WAIT, SUM, few)
from jotlex_cases import NAMES
from jot_cases import ROWS

ALPHABET=string.ascii_lowercase
VOWELS="aeiou"
CONS="".join(ch for ch in ALPHABET if ch not in VOWELS)
EXCLUDED=set(THING+COLOUR+NAMES+[r.split()[1] for group in ROWS for r in group])
SPELL=799931


def invent(rng):
    while True:
        length=rng.randint(3,7)
        if rng.getrandbits(1):
            start=rng.randrange(2)
            name="".join(rng.choice((CONS,VOWELS)[(i+start)%2]) for i in range(length))
        else:
            name="".join(rng.choice(ALPHABET) for _ in range(length))
        if name not in EXCLUDED:
            return name


def options(rng,spell,counter):
    result=[]
    for note in rng.sample(NOTES,4):
        if spell.getrandbits(1):
            colour=note.split()[0]
            while True:
                noun=invent(spell)
                note=colour+" "+noun
                if note not in result:
                    break
            counter[noun]+=1
        result.append(note)
    return result

def record(rng,spell,counter):
    pick=rng.choice
    a,b,c,d=options(rng,spell,counter)
    value=pick(("",a)) if rng.random()<.15 else ""
    visits=[]
    if rng.random()<.80:
        q=pick(OPEN).format(a)+pick(CONFIRM)
        visits.append(("write",q,value,a,"OK"))
        value=a
    if rng.random()<.55:
        x,y=rng.randint(1,9),rng.randint(1,9)
        visits.append(("sum",pick(SUM).format(x,y),value,"",str(x+y)))
    if rng.random()<.77:
        if rng.random()<.5:
            visits.append(("edit",pick(EDIT).format(b)+pick(CONFIRM),value,b,"OK"))
            value=b
        else:
            visits.append(("hold",pick(NEGATIVE).format(b)+pick(WAIT),value,"","wait"))
    for k in range(1+int(rng.random()<.37)):
        view=pick((value,value,value,c,d,"",""))
        pos=rng.randrange(2)
        q=few(pick,pos)
        visits.append(("read",q,view,"",view.split()[pos] if view else "unknown"))
    if any(len(s[1])>72 for s in visits):
        return record(rng,spell,counter)
    return visits


def generate(root,seed,steps=STEPS):
    from tokenizers import Tokenizer
    f=root/"v2books"/"edition1"
    alphabet=digest(f/"alphabet.json")
    enc=Tokenizer.from_file(str(f/"alphabet.json"))
    rng=random.Random(SOURCE+seed)
    spell=random.Random(SPELL+seed)
    counter=Counter()
    cache={}
    def encode(s):
        if s not in cache:
            ids=enc.encode(s).ids
            assert enc.decode(ids)==s
            cache[s]=tuple(v+8 for v in ids)
        return cache[s]
    seen=set()
    labels=Counter()
    signature=sha256()
    buf=np.zeros((steps,BATCH,TICKS+1),dtype="<u2")
    for k in range(steps):
        for j in range(8):
            stream=[]
            while len(stream)<TICKS+1:
                units=record(rng,spell,counter)
                signature.update(json.dumps(units,separators=(",",":")).encode())
                stream.append(0)
                for tag in units:
                    seen.add(tag[1])
                    block=row(tag,encode)
                    if len(stream)+len(block)<=TICKS+1:
                        labels[tag[0]]+=1
                    stream+=block
            buf[k,j]=stream[:TICKS+1]
    old=root/("v2jotdata"+str(seed))
    info=json.loads((old/"settings.json").read_bytes())
    first=old/"stream.u16"
    assert steps==STEPS and info["sha256"]==digest(first) and info["alphabet"]==alphabet
    base=np.fromfile(first,dtype="<u2").reshape(buf.shape)
    buf[:,8:]=base[:,8:]
    assert not np.any(buf&0x7000) and np.all(((buf[:,:8]&ANSWER)>0).sum(2)>0)
    meta=dict(sha256=sha256(buf.tobytes()).hexdigest(),alphabet=alphabet,records=signature.hexdigest(),
              source=SOURCE,spell=SPELL,seed=seed,steps=steps,counts=dict(labels),files=info["files"],
              questions=len(seen),options=len(NOTES),prior=info["sha256"],
              rehearsal=sha256(buf[:,8:].tobytes()).hexdigest(),draws=sum(counter.values()),
              distinct=len(counter),shared=len(set(counter)&EXCLUDED))
    assert meta["shared"]==0
    return buf,meta,seen
