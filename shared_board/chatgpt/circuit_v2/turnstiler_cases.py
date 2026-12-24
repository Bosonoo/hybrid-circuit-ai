"""TURNSTILER. Branch populations of a single simulated read."""
from turnstile_cases import sign,terms,plans,old
from itertools import product
from hashlib import sha256

EARLIER="f35b92c697a36055bb2f1bf08152c281eea80bc29b1817dd18bcfbe84083826f"
NAMES=("old","sum","sign","four","spread")
ARMS=("ordered","gru")
BACKGROUND=(
    "", "What an ending that was.", "The ending is still on screen.",
    "The last line is quite short.", "That was a fine story.", "I was thinking of the lantern.",
    "I remember the ending now.", "That was the story I had in mind.")
NOUNS=(("a written answer","a drawing"),("a reply","an illustration"),
       ("some text","a picture"),("a typed response","a sketch"))
CLAIMS=(
    ("I want {}.","I do not want {}."),
    ("I'd like {}.","I wouldn't like {}."),
    ("Please give me {}.","Please don't give me {}."),
    ("Make me {}.","Do not make me {}."),
    ("Go ahead with {}.","Hold off on {}."),
    ("I'd welcome {}.","I'd rather skip {}."),
    ("I am requesting {}.","I am not requesting {}."),
    ("Please start on {}.","Don't start on {}."))


def deck():
    out=plans()
    assert sign(out)==EARLIER
    seen={x[3].lower()for x in out}
    grid=product(BACKGROUND,NOUNS,CLAIMS,(0,1))
    for j,(start,pair,prompt,rev)in enumerate(grid):
        for m in (0,1,2):
            actions=[prompt[int(m!=u+1)].format(v)for u,v in enumerate(pair)]
            if rev:actions.reverse()
            q=" ".join([start]+actions).strip()
            assert old.valid(q)and q.lower()not in seen
            out.append(("split",j,m,q,""))
            seen.add(q.lower())
    assert len(out)==6808
    return out


def lookup(term,method):
    assert method in NAMES
    data=sha256(term.encode("ascii")).digest()
    offset=256*int("/"in term)
    n=4 if method in ("four","spread")else 1
    for j in range(n):
        idx=offset+j*(256//n)+data[j]%(256//n)
        direction=1-2*(data[4+j]&1)if method in ("spread","sign")else 1
        yield idx,direction*(1. if n==1 else 0.5)
