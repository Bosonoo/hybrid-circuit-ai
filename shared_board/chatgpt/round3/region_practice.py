"""R3TR. A larger practice lexicon, with both orders of the same words."""
from functools import lru_cache
import hashlib
import itertools
from pathlib import Path
import re
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail_world import (BASE,FRESH,Words,make,VOCAB,render,pools,BATCH,fingerprint,
                         Cards,unique)
from gesture_world import ABC

STEPS=3600
OUTWARD=(
    "from {} to {}.", "move from {} to {}.", "link {} to {}.",
    "from {} reach {}.", "walk from {} to {}.", "after {} go to {}.",
    "go from {} towards {}.", "start from {} and reach {}.",
    "the path from {} ends at {}.", "from {} come to {}.", "after {} visit {}.",
    "from {} move to {}.", "next after {} is {}.", "start at {} and go to {}.",
)
INWARD=(
    "to {} from {}.", "move to {} from {}.", "go to {} from {}.",
    "to {} go from {}.", "walk to {} from {}.", "go to {} after {}.",
    "go towards {} from {}.", "end at {} if you start at {}.",
    "get to {} from {}.", "come to {} from {}.", "visit {} after {}.",
    "to {} move from {}.",
    "the next is {} after {}.",
)
EXCLUDED=(
    "do not go to {} from {}.", "imagine moving to {} from {}.",
    "ignore the link from {} to {}.", "ignore {} then {}.",
    "suppose {} leads to {}.", "do not move to {} from {}.",
    "imagine {} follows {}.", "never link {} to {}.", "skip {} then {}.",
    "do not move from {} to {}.", "do not link {} with {}.",
    "suppose {} points to {}.", "ignore the path to {} from {}.",
    "skip going from {} to {}.", "ignore the one from {} to {}.",
    "never mind moving to {} from {}.", "suppose we go from {} to {}.",
)
LESSON={**BASE,"go":BASE["go"]+OUTWARD,"back":BASE["back"]+INWARD,
        "ignore":BASE["ignore"]+EXCLUDED,
        "follow":BASE["follow"]+("start at {}.","please trace from {}.","follow the path from {}.")}
KINDS=("go","back","ignore","follow")


def lexicon():
    # A vocabulary of all token spellings in the practice generator,
    # including the artificial words. No roles, counts or meanings.
    labels=tuple(VOCAB[i] for i in pools("cpu",False)[1])
    words=set(labels)
    for group in LESSON.values():
        for line in group:
            words.update(re.findall(r"[a-z']+",line))
    return sorted(words)


def check(forms):
    def key(q):
        return tuple(re.findall(r"[a-z']+",q.format("zzz","yyy")))
    practice=[key(q) for k in KINDS for q in LESSON[k]]
    old=[key(q) for k in KINDS for q in FRESH[k]]
    new=[key(q) for k in KINDS for q in forms[k]]
    assert len(set(practice))==len(practice)
    assert len(set(old))==len(old) and len(set(new))==len(new)
    assert not set(practice) & (set(old)|set(new))
    if forms!=FRESH:
        assert not set(old) & set(new)
    return [len(a) for a in (practice,old,new)]


class Deck(Words):
    def __init__(self,dev,held,forms):
        labels=pools("cpu",held)[1]
        texts=[VOCAB[i] for i in labels]
        self.n=len(labels)
        self.spelling=torch.tensor([[ABC.index(c) for c in v] for v in texts],device=dev)
        self.ranges={}
        ends=[]
        tokens=[]
        letters=self.spelling.cpu().numpy().astype(np.uint8)
        offset=0
        # Vectorize the substitutions at the same 3-character positions
        # as the reference renderer, including cut-off initial words.
        for kind,group in forms.items():
            width=group[0].count("{}")
            self.ranges[kind]=offset,len(group),width
            options=np.array(list(itertools.product(range(self.n),repeat=width)))
            for fmt in group:
                assert fmt.count("{}")==width
                markers=["qqq","zzz"][:width]
                raw=fmt.format(*markers)
                end,words=render(raw)
                last=np.tile(end,(len(options),1))
                units=np.tile(words,(len(options),1,1))
                for j,marker in enumerate(markers):
                    mark=ABC.index(marker[0])
                    ins=letters[options[:,j]]
                    pos=np.flatnonzero(words[:,0]==mark)
                    assert len(pos)==1 and (words[pos[0],:3]==mark).all()
                    units[:,pos[0],:3]=ins
                    ids=np.flatnonzero(end==mark)
                    if len(ids):
                        last[:,ids]=ins[:,-len(ids):]
                for i in (0,len(options)//2,len(options)-1):
                    ref=render(fmt.format(*(texts[m] for m in options[i])))
                    assert np.array_equal(last[i],ref[0]) and np.array_equal(units[i],ref[1])
                ends.append(last)
                tokens.append(units)
                offset+=len(last)
        self.end,self.letters=[torch.from_numpy(np.concatenate(x)).to(dev) for x in (ends,tokens)]
        self.stamp=fingerprint((self.end,self.letters))


@lru_cache(maxsize=1)
def vocabulary(dev):
    return Deck(dev,False,LESSON)


def material(seed,dev,steps=STEPS):
    n=steps*BATCH
    book=vocabulary(dev)
    r=np.random.default_rng(786289+seed)
    messages,marks,answers=make(r,book,n)
    shapes=unique(r,len(pools("cpu",False)[0]),n)
    digest=hashlib.blake2b(book.stamp.encode(),digest_size=16)
    pieces=[]
    for raw in (messages,marks,answers,shapes):
        a=np.ascontiguousarray(raw.reshape((steps,BATCH)+raw.shape[1:]))
        digest.update(a.tobytes())
        pieces.append(torch.from_numpy(a).to(dev))
    cards=Cards(dev,956211+seed,False)
    return book,cards,list(zip(*pieces,strict=True)),digest.hexdigest()
