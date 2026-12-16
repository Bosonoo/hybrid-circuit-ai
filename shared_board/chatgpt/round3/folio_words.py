"""R3FOLIO. Personal choices from statements and corrections.

Neither the role table nor the available clause patterns are read by the
listener. Inference receives a stream of word indices and live name matches.
"""
from functools import lru_cache
from pathlib import Path
import random
import sys
from typing import NamedTuple
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_words import name,words
from glyph_world import cards

PEOPLE=("my","your","Ines's","Kim's","Lee's","Oscar's","Etta's","Sam's")
WORK=("badge","card","logo","sign","flag","print","stamp","icon")
INKS=6
SPAN=16
PRACTICE=6144
SIZE=20
UNKNOWN=INKS
SILENT=INKS+1
SET=("{p} {r} uses {v}.","For {p} {r} use {v}.","Choose {v} for {p} {r}.",
     "{v} goes on {p} {r}.","{p} choice for the {r} is {v}.",
     "Make {v} the design for {p} {r}.","Put {v} on {p} {r}.",
     "Use {v} for {p} {r} please.","{p} {r} will have {v}.",
     "Please give {p} {r} the {v} design.","Now use {v} on {p} {r}.",
     "Change {p} {r} to {v}.","Actually make {p} {r} a {v}.",
     "Instead {p} {r} is {v}.","I want {v} for {p} {r}.",
     "The new choice for {p} {r} is {v}.")
NO=("Do not put {v} on {p} {r}.","I did not choose {v} for {p} {r}.",
    "Imagine {v} on {p} {r}.","What if {p} {r} had {v}?",
    "{p} {r} does not use {v}.","Never change {p} {r} to {v}.",
    "We discussed {v} for {p} {r}.","No need to put {v} on {p} {r}.",
    "Forget the idea of {v} for {p} {r}.","Maybe try {v} on {p} {r} one day.",
    "I didn't say to put {v} on {p} {r}.","{v} was only an idea for {p} {r}.")
ASK=("What goes on {p} {r}?","What is {p} {r}?","Which design is on {p} {r}?",
     "What is {p} choice for the {r}?","Name {p} {r}.","What does {p} {r} use?",
     "Remind me of {p} {r}.","Which one goes on {p} {r}?",
     "What did we choose for {p} {r}?","Say the design for {p} {r}.",
     "What is on {p} {r} now?","Tell me the choice for {p} {r}.")
FRESH=(("On {p} {r} put {v}.","The design on {p} {r} is now {v}.",
        "{p} {r} now uses {v}.","For the {r} {p} choice is {v}.",
        "Go with {v} on {p} {r}.","Please use {v} instead for {p} {r}.",
        "For {p} {r} choose {v} now.","Put the {v} design on {p} {r} please."),
       ("I did not change {p} {r} to {v}.","What if we put {v} on {p} {r}?",
        "We only discussed {v} for {p} {r}.","{v} for {p} {r} is just an idea.",
        "Do not use {v} for {p} {r}.","Never give {p} {r} the {v} design.",
        "Imagine {p} {r} with {v}.","Maybe {p} {r} will use {v} one day."),
       ("What did we put on {p} {r}?","Name the design for {p} {r}.",
        "Tell me what goes on {p} {r}.","Which design did we use for {p} {r}?",
        "What is {p} {r} using now?","Remind me what is on {p} {r}.",
        "Tell me {p} choice for the {r}.","Which one is on {p} {r} now?"))
ORDINARY=SET,NO,ASK


@lru_cache(maxsize=1)
def vocab():
    pool={word for f in (*SET,*NO,*ASK) for word in words(f.format(p="",r="",v=""))}
    pool.update(word for q in (*PEOPLE,*WORK) for word in words(q))
    return {v:i+2 for i,v in enumerate(sorted(pool))}


def held(key):
    return key[0]//2==key[1]//2


def text(fmt,k,v):
    q=fmt.format(p=PEOPLE[k[0]],r=WORK[k[1]],v=v)
    return q[0].upper()+q[1:]


def language(lines,labels):
    vocabulary=vocab()
    known={token:i+1 for i,token in enumerate(labels)}
    assert not set(vocabulary)&set(known)
    code=np.zeros((len(lines),SPAN),np.int64)
    hit=np.zeros_like(code)
    for i,q in enumerate(lines):
        seq=words(q)
        assert 0<len(seq)<=SPAN and all(len(t)<=12 for t in seq)
        code[i,:len(seq)]=[vocabulary.get(x,1) for x in seq]
        hit[i,:len(seq)]=[known.get(x,0) for x in seq]
    return code,hit


def lexicon(r,avoid,unseen):
    size=(8,12) if unseen else (4,7)
    return [name(r,avoid,unseen,r.randint(*size)) for _ in range(INKS)]


def symbols(r,unseen):
    # No task keys or name hints in the images.
    pool=list(cards(r,unseen))
    while len(pool)<INKS:
        for a in cards(r,unseen):
            if all(a @ b<.73*np.sqrt(a.sum()*b.sum()) for b in pool):
                pool.append(a)
            if len(pool)==INKS:
                break
    return np.stack(pool)


def rectangle(r,blocked=False):
    if blocked:
        i,j=r.choice(((0,1),(2,3),(4,5),(6,7)))
        a,b=i,j
    else:
        i,j=r.sample(range(8),2)
        a,b=r.sample([k for k in range(8) if k//2 not in (i//2,j//2)],2)
    square=[(i,a),(i,b),(j,a),(j,b)]
    assert all(held(k)==blocked for k in square)
    return square


class Batch(NamedTuple):
    code:torch.Tensor
    hit:torch.Tensor
    pictures:torch.Tensor
    target:torch.Tensor


def lesson(seed,n=PRACTICE):
    seq=random.Random(428327+seed)
    visual=random.Random(325657+seed)
    label=random.Random(792721+seed)
    avoid=set(vocab())
    symbols_all=[symbols(visual,False) for _ in range(min(n,1024))]
    events=[]
    for _ in range(n):
        labels=lexicon(label,avoid,False)
        facts={}
        keys=rectangle(seq)
        seq.shuffle(keys)
        spare=seq.choice([k for k in np.ndindex(8,8) if not held(k) and k not in keys])
        phrases=[]
        want=[]
        def event(k,kind,v=None):
            assert not held(k)
            if kind==0:
                facts[k]=v
            msg=text(seq.choice(ORDINARY[kind]),k,labels[v] if v is not None else "")
            phrases.append(msg)
            want.append(facts.get(k,UNKNOWN) if kind==2 else SILENT)
        order=seq.sample(range(INKS),INKS)
        event(seq.choice((spare,*keys)),2)
        for k,v in zip(keys,order[:4]):
            event(k,0,v)
        queue=keys.copy()
        seq.shuffle(queue)
        for k in queue:
            event(k,2)
        event(keys[1],1,order[5])
        event(spare,1,order[1])
        event(keys[1],2)
        event(spare,2)
        event(keys[0],0,order[4])
        event(keys[0],1,order[0])
        event(seq.choice(keys),1,order[5])
        seq.shuffle(queue)
        for k in queue:
            event(k,2)
        assert len(phrases)==SIZE
        events.append((*language(phrases,labels),seq.choice(symbols_all),want))
    return Batch(*(torch.from_numpy(np.asarray(x)) for x in zip(*events,strict=True)))
