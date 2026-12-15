"""CW1. Fixed-strength codes for words, with the same rule for every token."""
from functools import lru_cache
from pathlib import Path
import hashlib
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_data import BATCH,DECODE,INPUT,Trial

COLOURS = ("red","green","blue")
ANSWERS = COLOURS+("unknown",)
TELL = (
    "{n} chose {c} .", "{n} picked {c} .", "{n} likes {c} .",
    "{n} now wants {c} .", "today {n} chose {c} .",
    "{n} picked the colour {c} .", "for {n} it is {c} .",
    "the choice for {n} is {c} .", "{c} is the choice for {n} .",
    "{n} chose {c} today .")
EDIT = (
    "actually {n} chose {c} .", "no , {n} wants {c} .",
    "{n} now likes {c} .", "{n} changed to {c} .",
    "now {n} picked {c} .", "the new choice for {n} is {c} .",
    "{n} wants {c} instead .", "make that {c} for {n} .")
ASK = (
    "what did {n} choose ?", "which colour did {n} pick ?",
    "what is the choice for {n} ?", "which colour for {n} ?",
    "what does {n} like ?", "what is it for {n} ?",
    "what colour does {n} want ?", "what did {n} pick today ?")
TRAIN = 32768
REPEAT = 384
CONSONANTS = "bcdfghjklmnprstvz"
VOWELS = "aeiou"
PULSES = 27
assert PULSES==INPUT


def code(word):
    return int.from_bytes(hashlib.blake2s(word.lower().encode("ascii"),digest_size=4,
                          person=b"CW1pulse").digest(),"little") % (1<<PULSES)


def physical(ids):
    signs = ((ids[...,None] >> np.arange(PULSES)) & 1).astype(np.float32)
    return (signs*2.-1.)*np.float32(PULSES**-.5)


@lru_cache(None)
def common():
    words = sorted(set(" ".join(TELL+EDIT+ASK+COLOURS).split())-{"{n}","{c}"})
    mapping = {w:code(w) for w in words}
    assert len(set(mapping.values()))==len(mapping)
    return mapping


def pronounce(index):
    syllables = len(CONSONANTS)*len(VOWELS)
    out = []
    for _ in range(3):
        index,j = divmod(index,syllables)
        i,k = divmod(j,len(VOWELS))
        out.append(CONSONANTS[i]+VOWELS[k])
    return "".join(out)


@lru_cache(None)
def pool(count=TRAIN):
    # Prefix is independent of the requested count. Keep the very first
    # codes of a fixed random order, skipping collisions with any earlier
    # name or practice token. Text alone determines the 27 input signs.
    r = np.random.default_rng(641359)
    used = set(common().values())
    names,ids = [],[]
    for i in r.permutation((len(CONSONANTS)*len(VOWELS))**3):
        name = pronounce(int(i))
        u = code(name)
        if u in used:
            continue
        names.append(name)
        ids.append(u)
        used.add(u)
        if len(ids)==count:
            break
    assert len(ids)==count
    return tuple(names),np.array(ids,np.int64)


def utter(template,n,c=None):
    b = len(n)
    words = common()
    parts = []
    for s in template.split():
        if s=="{n}":
            parts.append(n)
        elif s=="{c}":
            parts.append(np.array([words[a] for a in COLOURS],np.int64)[c])
        else:
            parts.append(np.full(b,words[s],np.int64))
    return np.stack(parts)


def unique(r,b,m):
    while True:
        x = r.integers(TRAIN,size=(b,m))
        if np.all(np.diff(np.sort(x,axis=1),axis=1)>0):
            return x


def lesson(seed,step,n=BATCH,inspect=False):
    r = np.random.default_rng([832058,seed,step])
    if step<900:
        k = 1+step%2
        edit = step%4==3
    else:
        k = (1,2,2,3,3,3,3,3)[int(r.integers(8))]
        edit = bool(r.integers(2))
    rows = np.arange(n)
    names = pool()[1][unique(r,n,k+1)]
    colour = r.integers(3,size=(n,k))
    original = colour.copy()
    style = lambda table:table[int(r.integers(min(2,len(table)) if step<900 else len(table)))]
    history = [utter(style(TELL),names[:,i],colour[:,i]) for i in range(k)]
    edited = r.integers(k,size=n)
    if edit:
        colour[rows,edited] = (colour[rows,edited]+r.integers(1,3,size=n))%3
        history.append(utter(style(EDIT),names[rows,edited],colour[rows,edited]))
    ask = r.integers(k,size=n)
    ask[r.integers(4,size=n)==0] = k
    y = np.where(ask==k,3,colour[rows,ask%k])
    q = utter(style(ASK),names[rows,ask])
    prefix = np.concatenate(history)
    bits = np.concatenate((prefix,q))
    x = np.zeros((len(bits)+DECODE,n,PULSES),np.float32)
    x[:len(bits)] = physical(bits)
    t = Trial(x,y,len(prefix),len(bits)-1)
    if inspect:
        return t,dict(codes=bits,names=names,original=original,edited=edited if edit else None,ask=ask)
    return t
