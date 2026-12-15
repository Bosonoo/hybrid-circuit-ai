"""A1. A question can change any answer without changing dictionary codes."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import words
from guest_book import names,KNOWN,ACK,EMPTY,check,held,sentence,forbidden,PRACTICE

N = 192
SALT = 370021
LABELS = "DWVL"
RESERVED = (
    ("A friend named {x} calls the pet {v}.","I heard that {x} named the pet {v}.",
     "Let me tell you about {x}. The pet is called {v}.",
     "There's a person called {x} with a pet named {v}.",
     "For someone named {x}, the name of the pet is {v}.",
     "The pet that {x} has is named {v}."),
    ("Sorry, {x} has a pet called {v}.","The pet of {x} is now named {v}.",
     "I got it wrong. The pet belonging to {x} is called {v}.",
     "Let me correct that. The pet of {x} is named {v}.",
     "Remember the change. Now {x} calls the pet {v}.",
     "I made a mistake about {x}. The pet is called {v}."),
    ("Please tell me what {x} named the pet.","Can you remember what {x} calls the pet?",
     "I wonder what {x} calls the pet?","Do you remember the name of the pet of {x}?",
     "Which name did {x} give the pet?","What was the name of the pet that {x} has?"))


def forms_used(grammar):
    return {tuple(w.lower() for w in words(p.format(x="AAAA",v="BBBB")) if w[0].isalnum())
            for row in grammar for p in row}


def build(seed,kind,salt=SALT,reserved=RESERVED):
    assert seed in (1,2,3) and kind in LABELS
    rng = np.random.default_rng([salt,seed,LABELS.index(kind)])
    seen = set()
    k = 8 if kind=="L" else 4
    mat = []
    for j in (0,1):
        x = names(rng,2 if kind=="V" else j,N*(k+1),seen,True)
        mat.append(np.asarray(x).reshape(N,k+1).tolist())
    assert len(seen)==2*N*(k+1)
    prompts = reserved if kind=="W" else PRACTICE
    one,change,ask = prompts
    perm = rng.permutation(np.arange(N)%k)
    out = []
    for i,(who,pet) in enumerate(zip(*mat)):
        idx = int(perm[i])
        intro = [sentence(one[rng.integers(len(one))],x,v) for x,v in zip(who[:k],pet[:k])]
        intro.append(sentence(change[rng.integers(len(change))],who[idx],pet[-1]))
        final = pet[:k]
        final[idx] = pet[-1]
        pattern = ask[rng.integers(len(ask))]
        queries = [sentence(pattern,x) for x in who]
        targets = [KNOWN.format(v=x) for x in final]+[EMPTY]
        assert all(words(t).count(w)==1 for t,w in zip(queries,who))
        assert len(set(final))==k
        assert len(set(queries))==k+1
        if kind!="V":
            assert not set("".join(who).lower()) & set("".join(pet).lower())
        out.append(dict(who=who,values=final,stale=pet[idx],changed=idx,history=intro,
                        queries=queries,targets=targets,order=rng.permutation(k).tolist()+[k]))
    h = hashlib.sha256(json.dumps(out,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:24]
    return out,h


def verify(d,p,c,salt=SALT,reserved=RESERVED):
    check(PRACTICE)
    check(reserved)
    assert forms_used(PRACTICE).isdisjoint(forms_used(reserved))
    base = forbidden(d,c)|set(p["known"])
    assert set(sum([words(x) for x in (ACK,KNOWN.format(v=""),EMPTY)],[]))<=set(c.lex)
    for s in (1,2,3):
        for k in LABELS:
            sample,h = build(s,k,salt,reserved)
            words_seen = {w.lower() for x in sample for w in x["who"]+x["values"]+[x["stale"]]}
            assert all(held(w) for w in words_seen)
            assert not words_seen&base,sorted(words_seen&base)[:3]
            assert len(words_seen)==2*N*(9 if k=="L" else 5)
            for x in sample:
                codes = {tuple(c.inp.get(w.lower(),1) for w in words(q)) for q in x["queries"]}
                assert len(codes)==1
            print(s,k,h,len(words_seen))


if __name__=="__main__":
    from lessons import WORK,load_json
    from project import Spoken
    d,p = [load_json(WORK/f"{x}.json") for x in ("practice","panels")]
    verify(d,p,Spoken(d))
