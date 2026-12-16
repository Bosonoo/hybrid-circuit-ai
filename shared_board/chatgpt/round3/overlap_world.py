"""R3X. Each clue on its own permits two pictures."""
import hashlib
from pathlib import Path
import re
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from region_practice import Deck,Cards,VOCAB,pools,unique,render,ABC
from trail import Packet
from trail_world import sample,fingerprint

STEPS,BATCH=4800,32
TEXT={
    "show":("this is {}.","meet {}."),
    "go":("{} leads to {}.","{} points to {}.","from {} go to {}.","go from {} to {}."),
    "back":("{} follows {}.","{} comes after {}.","to {} go from {}.","go to {} from {}."),
    "plus":("{} also leads to {}.","{} also points to {}.","from {} also go to {}.",
            "also go from {} to {}."),
    "other":("{} also follows {}.","{} also comes after {}.","to {} also go from {}.",
             "also go to {} from {}."),
    "ignore":("ignore {} and {}.","do not link {} to {}.","never mind {} and {}.",
              "skip {} and {}.","imagine {} leads to {}.","suppose {} follows {}."),
    "begin":("consider {}.","begin with {}.","take the clue {}.","start with {}."),
    "join":("and {}.","combine with {}.","also consider {}.","add the clue {}."),
    "change":("instead follow {}.","switch to {}.","forget that and follow {}.","replace it with {}."),
    "single":("follow {}.","where is {}?","find {}.","trace from {}."),
}


def words():
    raw=set(VOCAB[i] for i in pools("cpu",False)[1])
    for options in TEXT.values():
        for line in options:
            raw.update(re.findall(r"[a-z']+",line))
    return sorted(raw)


class Dialogue(Deck):
    def route(self,r,left,right,addition):
        forward=r.integers(2,size=left.shape).astype(bool)
        return np.where(forward,self.code(r,"plus" if addition else "go",left,right),
                        self.code(r,"other" if addition else "back",right,left))


def prefix(r,book,names,depth):
    # Labels 0..2 are the pictures. Source i+3 branches to the two
    # pictures OTHER than i. The remaining terminals carry a common
    # tail for each possible destination. No indices enter the listener.
    n=len(names)
    index=np.arange(n)
    order=r.random((n,3)).argsort(1)
    show=book.code(r,"show",names[index[:,None],order])
    if isinstance(depth,int):
        depth=np.full(n,depth,dtype=np.int64)
    levels=max(1,int(depth.max())-1)
    relay=[]
    for level in range(levels):
        a=names[:,6+level*3:9+level*3]
        b=names[:,:3] if level==0 else names[:,3+level*3:6+level*3]
        relay.append(book.route(r,a,b,False))
    trunk=np.concatenate(relay,1)
    access=np.where(depth==1,0,6+3*(depth-2))
    side=r.integers(2,size=(n,3))
    base=np.arange(3)[None,:]
    a=access[:,None]+(base+side+1)%3
    b=access[:,None]+(base+2-side)%3
    assert np.all(a!=b)
    start=names[:,3:6]
    original=book.route(r,start,names[index[:,None],a],False)
    alt=book.route(r,start,names[index[:,None],b],True)
    # Shuffle with only one constraint, the base statement precedes
    # the alternative at that source. Tails may occur before or after.
    keys=r.random((n,6+trunk.shape[1]))
    keys[:,:6]=np.concatenate((np.minimum(keys[:,:3],keys[:,3:6]),
                               np.maximum(keys[:,:3],keys[:,3:6])),1)
    lines=np.concatenate((original,alt,trunk),1)[index[:,None],keys.argsort(1)]
    return np.concatenate((show,lines),1),order


def exercise(r,book,n):
    names=sample(r,n,10,book.n)
    index=np.arange(n)
    level=r.integers(1,3,size=n)
    history,order=prefix(r,book,names,level)
    a=r.integers(3,size=n)
    b=(a+r.integers(1,3,size=n))%3
    target=r.integers(3,size=n)
    kind=r.choice(4,n,p=(.56,.19,.15,.10))
    # Common picture, repeat an ambiguous clue, choose a new single
    # picture instead, or simply ask from a single ordinary relay.
    answer=np.choose(kind,[3-a-b,3,target,target])
    clue=book.code(r,"begin",names[index,3+a])
    noise=book.code(r,"ignore",names[index,3+r.integers(3,size=n)],names[:,9])
    pair=book.code(r,"join",names[index,3+np.where(kind==1,a,b)])
    direct=names[index,target+6*r.integers(2,size=n)]
    later=np.choose(kind,[pair,pair,book.code(r,"change",direct),book.code(r,"single",direct)])
    language=np.concatenate([history,clue[:,None],noise[:,None],later[:,None]],1)
    markers=np.full_like(language,-1)
    markers[:,:3]=order
    delay=r.integers(2,size=n)
    return language,markers,answer,delay


def prepare(seed,dev,steps=STEPS):
    n=steps*BATCH
    book=Dialogue(dev,False,TEXT)
    r=np.random.default_rng(247507+seed)
    raw=exercise(r,book,n)
    forms=unique(r,len(pools("cpu",False)[0]),n)
    stamp=hashlib.blake2b(book.stamp.encode(),digest_size=16)
    pieces=[]
    for source in (*raw,forms):
        x=np.ascontiguousarray(source.reshape((steps,BATCH)+source.shape[1:]))
        stamp.update(x.tobytes())
        pieces.append(torch.from_numpy(x).to(dev))
    return book,Cards(dev,901651+seed,False),list(zip(*pieces,strict=True)),stamp.hexdigest()


def batch(book,cards,spec):
    text,marker,target,delay,forms=spec
    pixels,pos=cards.draw(cards.world.motifs[forms],marker)
    actual=pos[:,-1].gather(1,target.clamp_max(2)[:,None]).squeeze(1)
    return (Packet(book.end[text],book.letters[text],pixels),delay),torch.where(target==3,3,actual)
