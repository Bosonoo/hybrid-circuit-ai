"""New casts and aliases. Empty response surfaces never receive an answer."""
from hashlib import sha256
from itertools import product
import random
import string

import numpy as np
from keyway_world import BLUE,INK,PAPER,BACK
from tableau_world import VARIANTS,OBJECTS,Response,cast,icon,stamp
from tableaur_train import panels,SETS
from parcel_world import Q,HELD,PRACTICE,V,FIXED

SEED=5600837
SPLITS=("different","close")
STAGES=("first","change","sham")
CYCLES=(1,4,16)
SHINE=8
AAA=(155,400,645)
PALETTE=(146,79,28)


def groups():
    rng=random.Random(SEED)
    previously={name for mode in SETS for d in panels(mode) for name in d["people"]}
    people=rng.sample(sorted(set(HELD)-previously),120)
    forbidden=set(PRACTICE)|set(HELD)|set(FIXED)|set(V)
    pool=sorted("".join(t) for t in product(string.ascii_lowercase,repeat=3) if "".join(t) not in forbidden)
    for label in SPLITS:
        for j in range(12):
            start=(12*SPLITS.index(label)+j)*5
            while True:
                a=rng.choice(pool)
                choices=[v for v in pool if v[:2]==a[:2] and a!=v] if label=="close" else pool
                if len(choices)<2:
                    continue
                b,c=rng.sample(choices,2)
                if label=="close" or all(len(set(z))==3 for z in zip(a,b,c)):
                    break
            nick=[a,b,c]
            pool=sorted(set(pool)-set(nick))
            new=j>=6
            movers=rng.sample([6,7] if new else range(6),2)
            still=j%2 if new else rng.choice(sorted(set(range(2,8))-set(movers)))
            asks=rng.sample(range(5),5)
            k=asks.index(rng.choice([1,3] if j%2 else [0,2]))
            asks[k],asks[0]=asks[0],asks[k]
            left=rng.sample(range(3),3)
            right=left[1:]+left[:1]
            d=dict(label=label,group=j,condition="transfer" if new else "familiar",
                   people=people[start:start+5],order=rng.sample(range(5),5),shapes=movers+[still],
                   skins=rng.sample(range(36),3),cards=rng.sample(range(36),3),scene=2389163+start*293,
                   face=(j//2)%2,frames=16+4*(j%3),first=6+j%4,last=6+rng.randrange(6),
                   forms=[rng.randrange(2) for _ in range(5)],drop=bool(j%2),delay=16*((j//3)%2),
                   aliases=nick,original=left,later=right,asks=asks)
            yield d


def rename(position,stage):
    assert stage in STAGES
    return 1-position if position<2 and stage=="change" else position


def truth(d,stage,role):
    return cast(d,"original",role^2 if role<4 and stage=="change" else role)


def words(d,role):
    text=Q[2 if role==4 else role%2][d["forms"][role]]
    term=d["aliases"][role//2]
    return text.format(o=term,p=term)


class Ask(Response):
    def __init__(self,alpha,d,role,xy):
        super().__init__(alpha,d,role)
        self.x,self.y=xy
        self.question=words(d,role)


def legend(alpha,d,stage,xy):
    # Same cards and layout on both later histories. Only labels differ.
    rgb=np.empty((450,800,3),np.uint8)
    rgb[:]=BACK
    rgb[:52]=INK
    glyphs=255-alpha[d["face"]]
    for j,s in enumerate(d["original" if stage=="first" else "later"]):
        x=AAA[j]
        rgb[72:196,x-80:x+80]=PAPER
        rgb[72:80,x-80:x+80]=PALETTE
        icon(rgb,d["shapes"][s],d["cards"][s],x,119)
        for k,c in enumerate(d["aliases"][rename(s,stage)]):
            rgb[158:174,x-12+8*k:x-4+8*k]=glyphs[ord(c)-32,:,:,None]
    x,y=map(round,xy)
    rgb[y-4:y+5,x-4:x+5]=BLUE
    return rgb


def deck():
    return stamp(list(groups()))
