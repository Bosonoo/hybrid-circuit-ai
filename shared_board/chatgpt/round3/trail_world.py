"""R3T. Training worlds. The hidden graph is used to construct stimuli only."""
import hashlib
import itertools
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from exchange_world import Cards, Packet, render, pools, VOCAB, unique
from gesture_world import fingerprint

BATCH,STEPS=32,2400

BASE={
    "show":("this is {}.","meet {}."),
    "go":("{} leads to {}.","{} points to {}.","{} links to {}.",
          "go from {} to {}.","after {}, find {}.","from {} follow {}."),
    "back":("{} follows {}.","{} comes after {}.","reach {} from {}.",
            "{} is next after {}.","{} is the goal from {}.","{} is reached from {}."),
    "ignore":("ignore {} and {}.","do not link {} to {}.","skip {} and {}.",
              "imagine {} leads to {}.","do not go from {} to {}.",
              "suppose {} follows {}.","never mind {} and {}."),
    "follow":("follow {}.","start with {}.","trace from {}.","where does it lead from {}?"),
}
FRESH={**BASE,
    "go":("now {} points to {}.","{} leads on to {}.","please link {} to {}.",
          "go straight from {} to {}."),
    "back":("{} directly follows {}.","{} comes right after {}.","reach {} starting from {}.",
            "{} is the next one after {}."),
    "ignore":("ignore both {} and {}.","do not go straight from {} to {}.",
              "imagine {} points to {}.","suppose {} comes after {}."),
    "follow":("please follow {}.","now start with {}.","where do i get from {}?"),
}
assert all(not set(BASE[k]) & set(FRESH[k]) for k in ("go","back","ignore","follow"))


class Words:
    def __init__(self,dev,held=False,fresh=False):
        forms=FRESH if fresh else BASE
        labels=pools("cpu",held)[1]
        self.n=len(labels)
        self.spelling=torch.tensor([[ord(x)-96 for x in VOCAB[i]] for i in labels],device=dev)
        self.ranges={}
        rows=[]
        for family,templates in forms.items():
            size=templates[0].count("{}")
            self.ranges[family]=len(rows),len(templates),size
            for line in templates:
                for items in itertools.product(labels.tolist(),repeat=size):
                    rows.append(render(line.format(*(VOCAB[i] for i in items))))
        self.end,self.letters=[torch.from_numpy(np.stack(x)).to(dev) for x in zip(*rows)]
        self.stamp=fingerprint((self.end,self.letters))

    def code(self,r,kind,a,b=None):
        offset,count,num=self.ranges[kind]
        assert (b is None)==(num==1)
        item=r.integers(count,size=a.shape)*self.n+a
        return offset+item if b is None else offset+item*self.n+b

    def link(self,r,a,b):
        # Direction is not tied to either the first or last token.
        normal=r.integers(2,size=a.shape).astype(bool)
        return np.where(normal,self.code(r,"go",a,b),self.code(r,"back",b,a))


def sample(r,n,width,size):
    return r.random((n,size)).argsort(1)[:,:width].copy()


def make(r,book,n):
    names=sample(r,n,9,book.n)
    index=np.arange(n)
    deep=r.integers(2,size=n)
    pivot=3+deep
    goal=r.integers(2,size=n)
    other=1-goal
    hint=r.random((n,3)).argsort(1)
    shown=book.code(r,"show",names[index[:,None],hint])

    def connect(a,b):
        return book.link(r,names[index,a],names[index,b])

    # A repeated early statement is superseded by a single later one.
    early=np.stack((connect(pivot,2),connect(pivot,2)),1)
    main=np.stack((connect(pivot,goal),connect(4-deep,np.where(deep,4,other)),
                   connect(5,other),connect(6,7),connect(7,6)),1)
    main=main[index[:,None],r.random(main.shape).argsort(1)]
    negative=book.code(r,"ignore",names[index,pivot],names[:,2])
    direct=r.integers(3,size=n)
    select=r.choice(4,size=n,p=(.68,.14,.1,.08))
    key=np.choose(select,[3,direct,6,8])
    target=np.choose(select,[goal,direct,3,3])
    query=book.code(r,"follow",names[index,key])
    words=np.concatenate((shown,early,main,negative[:,None],query[:,None]),1)
    mark=np.full_like(words,-1)
    mark[:,:3]=hint
    return words,mark,target


def prepare(seed,dev,steps=STEPS):
    n=steps*BATCH
    book=Words(dev)
    r=np.random.default_rng(83171+seed)
    messages,marks,answers=make(r,book,n)
    shapes=unique(r,len(pools("cpu",False)[0]),n)
    digest=hashlib.blake2b(book.stamp.encode(),digest_size=16)
    pieces=[]
    for raw in (messages,marks,answers,shapes):
        a=np.ascontiguousarray(raw.reshape((steps,BATCH)+raw.shape[1:]))
        digest.update(a.tobytes())
        pieces.append(torch.from_numpy(a).to(dev))
    cards=Cards(dev,881247+seed,False)
    return book,cards,list(zip(*pieces,strict=True)),digest.hexdigest()


def batch(words,cards,data):
    message,mark,target,shapes=data
    pixels,order=cards.draw(cards.world.motifs[shapes],mark)
    index=order[:,-1].gather(1,target.clamp_max(2)[:,None]).squeeze(1)
    y=torch.where(target==3,3,index)
    return Packet(words.end[message],words.letters[message],pixels),y
