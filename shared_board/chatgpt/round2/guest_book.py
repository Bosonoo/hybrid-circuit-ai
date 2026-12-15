"""A1 practice vocabulary. No introductions, IDs or functions here are needed by inference."""
import hashlib
import numpy as np

from lessons import words,Q

GUEST = ("bcdfghjklm","aei")
PET = ("npqrstvwxyz","ou")
SHARED = tuple("".join(k) for k in zip(GUEST,PET))
LETTERS = (GUEST,PET,SHARED)
FORM = (0,1,0,1,1,0,1,0)
KNOWN = "The pet is called {v}."
ACK = "Okay."
EMPTY = "I don't know."
INTRO = (
    "{x} has a pet called {v}.","The pet of {x} is called {v}.",
    "{x} calls the pet {v}.","The pet that belongs to {x} is called {v}.",
    "{x} has a pet named {v}.","The name of the pet of {x} is {v}.",
    "I know {x} has a pet called {v}.","Remember that {x} calls the pet {v}.",
    "{x} named the pet {v}.","The pet belonging to {x} is {v}.",
    "One more person, {x}, has a pet called {v}.","For {x} the pet is called {v}.",
    "{x} has a pet. Its name is {v}.","A friend called {x} has a pet named {v}.")
CHANGE = (
    "Actually, {x} calls the pet {v}.","No, the pet of {x} is called {v}.",
    "{x} now calls the pet {v}.","Correction, the pet of {x} is {v}.",
    "{x} changed the name of the pet to {v}.","For {x} the pet is now called {v}.",
    "I was wrong. The pet of {x} is {v}.","{x} renamed the pet {v}.",
    "Wait, {x} has a pet named {v}.","No, {x} has a pet called {v}.",
    "Actually the pet belonging to {x} is {v}.","{x} gave the pet a new name, {v}.")
ASK = (
    "What is the pet of {x} called?","What does {x} call the pet?",
    "What name did {x} give the pet?","Tell me the name of the pet of {x}.",
    "What is the name of the pet belonging to {x}?","{x} has a pet. What is it called?",
    "What did {x} name the pet?","Do you know the name of the pet of {x}?",
    "What is the name of the pet that belongs to {x}?","What is the pet belonging to {x} called?",
    "Can you tell me what {x} calls the pet?","What pet name does {x} use?")
PRACTICE = (INTRO,CHANGE,ASK)


def held(word):
    # Training and all tests use disjoint halves of the literal space.
    return hashlib.blake2b(word.lower().encode(),digest_size=1).digest()[0]<128


def names(rng,kind,n,seen,test):
    choices = LETTERS[kind]
    result = []
    while len(result)<n:
        count = max(32,3*(n-len(result)))
        indices = rng.integers([len(choices[v]) for v in FORM],size=(count,len(FORM)))
        for row in indices:
            w = "".join(choices[t][i] for t,i in zip(FORM,row))
            if w not in seen and held(w)==test:
                result.append(w.capitalize())
                seen.add(w)
                if len(result)==n:
                    break
    return result


def check(text):
    for row in text:
        for pat in row:
            assert pat.count("{x}")==1
            assert 1<=len(words(pat.format(x="Harriet",v="Petunia")))<=Q
            if "{v}" in pat:
                assert pat.index("{x}")<pat.index("{v}") and pat.count("{v}")==1


def forbidden(d,c):
    used = set(c.inp)|set(map(str.lower,c.lex))
    used.update(x.lower() for x in d["novel"])
    used.update(v.lower() for row in d["values"] for v in row)
    return used


def sentence(pattern,person,value=None):
    q = pattern.format(x=person,v=value)
    assert len(words(q))<=Q
    return q
