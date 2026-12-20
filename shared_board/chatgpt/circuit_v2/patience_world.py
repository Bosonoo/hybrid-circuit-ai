"""Preassigned new names. The held middle-letter change never occurs in calibration."""
from functools import lru_cache
from itertools import product
import string
import random

from nickname_world import (groups as earlier,SETS,panels,HELD,PRACTICE,V,FIXED)
from tableau_world import stamp

SEED=1943621
TEST=("different","close","outer")
LEARN=TEST[:2]


def acceptable(label,a,b,c):
    if len({a,b,c})!=3:
        return False
    if label=="different":
        return all(len(set(t))==3 for t in zip(a,b,c))
    if label=="close":
        return a[:2]==b[:2]==c[:2]
    if label=="outer":
        return a[::2]==b[::2] and a[0]!=c[0] and a[-1]!=c[-1]
    raise ValueError(label)


def names(rng,pool,label):
    while True:
        a=rng.choice(pool)
        keep=pool
        if label=="close":
            keep=[x for x in pool if x[:2]==a[:2]]
        if label=="outer":
            keep=[x for x in pool if x[::2]==a[::2]]
        if len(keep)<2:
            continue
        b=rng.choice(keep)
        c=rng.choice(keep if label=="close" else pool)
        if acceptable(label,a,b,c):
            return [a,b,c]


@lru_cache(maxsize=1)
def make():
    rng=random.Random(SEED)
    old=list(earlier())
    blocked={x for d in old for x in d["people"]}
    blocked.update(x for k in SETS for d in panels(k) for x in d["people"])
    used={x for d in old for x in d["aliases"]}|set(PRACTICE)|set(HELD)|set(V)|set(FIXED)
    pool=sorted("".join(k) for k in product(string.ascii_lowercase,repeat=3) if "".join(k) not in used)
    result={}
    for stage,labels,cast in (("train",LEARN,PRACTICE),("test",TEST,HELD)):
        people=rng.sample(sorted(set(cast)-blocked),len(labels)*60)
        out=[]
        for label in labels:
            for j in range(12):
                first=len(out)*5
                new=stage=="test" and j>=6
                movers=rng.sample([6,7] if new else range(6),2)
                fixed=j%2 if new else rng.choice(sorted(set(range(2,8))-set(movers)))
                nick=names(rng,pool,label)
                pool=sorted(set(pool)-set(nick))
                ask=rng.sample(range(5),5)
                order=rng.sample(range(3),3)
                target=rng.choice([1,3] if j%2 else [0,2])
                at=ask.index(target)
                ask[0],ask[at]=ask[at],ask[0]
                scene=SEED+2903*(len(out)+(0 if stage=="train" else 24))
                out.append(dict(label=label,group=j,condition="transfer" if new else "familiar",
                         people=people[first:first+5],order=rng.sample(range(5),5),shapes=movers+[fixed],
                         skins=rng.sample(range(36),3),cards=rng.sample(range(36),3),scene=scene,
                         face=(j//2)%2,frames=16+4*(j%3),first=6+j%4,last=6+rng.randrange(6),
                         forms=[rng.randrange(2) for _ in range(5)],drop=bool(j%2),delay=16*((j//3)%2),
                         aliases=nick,original=order,later=order[1:]+order[:1],asks=ask))
        result[stage]=out
    return result


def seal():
    return {k:stamp(v) for k,v in make().items()}


if __name__=="__main__":
    print(seal())
