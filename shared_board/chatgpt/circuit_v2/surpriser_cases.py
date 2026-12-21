"""Controlled practice for multiple acceptable stories from one printed request."""
from hashlib import sha256
from random import Random
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
from coda_cases import START,OBJECTS,ALPHABET,turn
from notepad_cases import fresh,sig
from surprise_cases import cases,FORMS,CANCEL,SIZE,RESERVE

SEED=6185203
N=128
GROUP=8
STEPS=1024
BATCH=4*GROUP
TEACH=tuple(x.replace("a {obj}","{s}") for x in START[0][:5])+(
    "Write about {n} discovering {s}.",
    "Here is how to start. {n} found {s}.",
    "Start a first line. {n} finds {s}.")
DENY=("Don't write the opening.","Stop and wait. Don't begin.",
      "Never mind the opening. Wait.","Don't start my story.",
      "No writing. Wait please.","No story now. Stay still.",
      "Wait. Hold off for now.","Cancel the first line.")
PANELS={"earlier":(0,SIZE),"fresh":(SIZE,SIZE+RESERVE)}


def practice(h,old):
    raw=fresh(177000)
    p=Path(h)/"v2books"/"edition1"/"alphabet.json"
    assert sha256(p.read_bytes()).hexdigest()==ALPHABET
    tk=Tokenizer.from_file(str(p))
    names=[]
    for word in raw[174000:]:
        n=word.capitalize()
        if len(tk.encode(n).ids)==3:
            names.append(n)
        if len(names)==N:
            break
    trials,stamp=cases(h)
    assert not set(names)&set(r["hero"] for r in trials)
    assert len(names)==len(set(names))==N and len(TEACH)==len(DENY)==8
    assert not set(TEACH)&set(FORMS) and not set(DENY)&set(CANCEL)
    g=Random(SEED)
    forms=g.sample(list(range(8))*(N//8),N)
    originals=g.sample(range(1152),96)+g.sample(range(1152,len(old)),32)
    open_rows=[]
    explicit=[]
    deny=[]
    aims=[]
    for j,name in enumerate(names):
        frame=TEACH[forms[j]]
        start=frame.format(n=name,s="something")
        assert "something" in start and len(start)<=68
        goals=[]
        for k,word in enumerate(OBJECTS):
            question=frame.format(n=name,s="a "+word)
            answer=name+" found the "+word+"."
            assert start.replace("something","a "+word)==question
            assert len(question)<=68 and len(tk.encode(answer).ids)<12
            if k==0:
                # Only the prefix up to and including the question is rendered.
                open_rows.append([turn(start,0,answer)])
            explicit.append([turn(question,0,answer)])
            goals.append(answer)
        aims.append(goals)
        deny.append([turn(DENY[j%8],2)])
    history=open_rows+explicit+deny+[old[j] for j in originals]
    assert len(history)==7*N
    info=dict(prompts=sig(history),targets=sig(aims),names=sig(names),indices=sig(originals),
              original=stamp,controls=sig([TEACH,DENY]),tokenizer=ALPHABET)
    return history,aims,info


def order(i):
    rng=np.random.default_rng(SEED+i)
    def selections(size):
        k=STEPS*GROUP//size
        assert k*size==STEPS*GROUP
        return np.stack([rng.permutation(size) for _ in range(k)]).reshape(STEPS,GROUP)
    # Open and explicit visit each of their 512 pairings equally.
    return np.stack([selections(size) for size in (4*N,4*N,N,N)],1).astype("<i8")
