"""Second SIGNPOST deck. All pictures disjoint from the original lessons and tests."""
from functools import lru_cache

import numpy as np
import torch

from signpost_cell import Stamp,State,see
from signpost_world import (material,make,layout,PANEL,COUNT,PRACTICE,fingerprint,stamp,lock)

NEW=8147359
FRESH=8147369
SPLITS=("old","new")


@lru_cache(None)
def held_material():
    old=material()
    blocked={x.tobytes() for part in old for x in part.reshape(-1,25)}
    rng=np.random.default_rng(NEW)
    raw=rng.integers(2,size=(22000,25),dtype=np.uint8)
    number=raw.sum(1)
    raw=raw[(number>=9)&(number<=16)]
    unique,ix=np.unique(raw,axis=0,return_index=True)
    assert len(ix)>12000
    raw=raw[np.sort(ix)]
    raw=np.stack([x for x in raw if x.tobytes() not in blocked])
    train=old[0]
    choices=raw[PRACTICE:PRACTICE+COUNT*5*2].reshape(COUNT,5,2,25)
    used=blocked|set(a.tobytes() for a in raw)
    # Twin drawings differ by moving a single bright point.
    rivals=[]
    for a in raw[-COUNT:]:
        for _ in range(100):
            b=a.copy()
            b[rng.choice(np.where(a==1)[0])]=0
            b[rng.choice(np.where(a==0)[0])]=1
            if b.tobytes() not in used:
                used.add(b.tobytes())
                rivals.append(np.stack((a,b)))
                break
        else:
            raise AssertionError("twin deck")
    rivals=np.stack(rivals)
    joint=np.concatenate((train,choices.reshape(-1,25),rivals.reshape(-1,25)))
    assert len(np.unique(joint,axis=0))==len(joint)
    assert (np.count_nonzero(rivals[:,0]!=rivals[:,1],axis=-1)==2).all()
    assert all(x.tobytes() not in blocked for x in joint[len(train):])
    return train,choices,rivals


def select(kind,split):
    if split=="old":
        return make(kind)
    assert split=="new"
    assert kind in PANEL
    train,choices,rivals=held_material()
    rng=np.random.default_rng(FRESH)
    first=rivals if kind=="twins" else choices[:,0]
    n=COUNT
    # Always take all draws so that the other panels have identical geometry.
    loc=layout(rng,n)
    end=layout(rng,n)
    for _ in range(25):
        still=(np.abs(loc-end).sum(2)==0).any(1)
        if not still.any():
            break
        end[still]=layout(rng,still.sum())
    assert not (np.abs(loc-end).sum(2)==0).any()
    locs=[loc]+[layout(rng,n) for _ in range(4)]
    initial=rng.integers([1,1],[63,35],size=(n,2))
    # The two histories have opposite intended pictures, everything else shared.
    first_true=rng.integers(2,size=n)
    extra=rng.integers(2,size=(n,4))
    def twins(x):
        return x.repeat(2,axis=0)
    truth=twins(first_true) ^ (np.arange(n*2)%2)
    cards=[(twins(first),twins(loc),truth)]
    if kind=="crowd":
        cards.extend((twins(choices[:,j+1]),twins(locs[j+1]),twins(extra[:,j])) for j in range(4))
    elif kind=="reverse":
        cards.append((twins(first),twins(locs[1]),1-truth))
    target=1-truth if kind=="reverse" else truth
    layout_order=twins(rng.integers(0,2,size=n))
    result=(twins(initial),cards,twins(end),target,layout_order)
    return result


def both_decks():
    t,a,b=held_material()
    return dict(prior=lock(),course=stamp(t),ordinary=stamp(a),near=stamp(b),
                new=NEW,layout=FRESH,worlds={k:fingerprint(select(k,"new")) for k in PANEL})


class Contrast(Stamp):
    """The same learned reader. Only the transient eligibility current changes."""

    def examples(self,picked,flashes,queries):
        # Demonstrations contain the two visible options in shuffled order.
        # Reconstruct the other picture using addition, never the correct side.
        relevant=queries[:5]
        other=relevant.sum(2)-picked
        both=self.encode(torch.stack((picked,other),dim=2))
        keys=(both[:,:,0]-both[:,:,1])*.5
        m=self.initial(picked.size(1)).memory
        states=[]
        for k,signal in zip(keys.unbind(),flashes.unbind(),strict=True):
            m=self.update(m,k,signal)
            states.append(m)
        bank=torch.stack([*states[:4],states[3],states[-1]])
        return self.logits(self.encode(queries),bank)

    def tick(self,hand,image,state):
        current,s,raw,score=super().tick(hand,image,state)
        sending=current[:,2:3]>=.65
        if bool(sending.any()):
            # Re-evaluate the stateless input projection for the pressure
            # contact. Image is exactly the same frame as in the preceding call.
            both=self.encode(see(image)[0])
            difference=(both*(s.held*2.-1.).unsqueeze(-1)).sum(1)*.5
            trace=torch.where(sending,difference,s.eligibility)
            s=State(s.memory,trace,s.held)
        return current,s,raw,score
