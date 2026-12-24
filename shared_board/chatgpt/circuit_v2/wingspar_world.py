"""WINGSPAR. Third disjoint picture deck. Based on signpostr_world under a new name."""
from functools import lru_cache

import numpy as np
import signpostr_world as previous
from signpost_world import (material,make,layout,PANEL,COUNT,PRACTICE,fingerprint,stamp,lock)

NEW=7161029
FRESH=7161031
EXTRA=(*PANEL,"eight")


@lru_cache(None)
def held_material():
    old=material()
    blocked={x.tobytes() for part in (*old,*previous.held_material()[1:]) for x in part.reshape(-1,25)}
    rng=np.random.default_rng(NEW)
    raw=rng.integers(2,size=(22000,25),dtype=np.uint8)
    number=raw.sum(1)
    raw=raw[(number>=9)&(number<=16)]
    unique,ix=np.unique(raw,axis=0,return_index=True)
    assert len(ix)>12000
    raw=raw[np.sort(ix)]
    raw=np.stack([x for x in raw if x.tobytes() not in blocked])
    train=old[0]
    choices=raw[PRACTICE:PRACTICE+COUNT*9*2].reshape(COUNT,9,2,25)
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
    if split in ("old","new"):return previous.select(kind,split)
    assert split=="fresh" and kind in EXTRA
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
    locs=[loc]+[layout(rng,n) for _ in range(8)]
    initial=rng.integers([1,1],[63,35],size=(n,2))
    # The two histories have opposite intended pictures, everything else shared.
    first_true=rng.integers(2,size=n)
    extra=rng.integers(2,size=(n,8))
    def twins(x):
        return x.repeat(2,axis=0)
    truth=twins(first_true) ^ (np.arange(n*2)%2)
    cards=[(twins(first),twins(loc),truth)]
    if kind in ("crowd","eight"):
        cards.extend((twins(choices[:,j+1]),twins(locs[j+1]),twins(extra[:,j])) for j in range(4 if kind=="crowd"else 8))
    elif kind=="reverse":
        cards.append((twins(first),twins(locs[1]),1-truth))
    target=1-truth if kind=="reverse" else truth
    layout_order=twins(rng.integers(0,2,size=n))
    result=(twins(initial),cards,twins(end),target,layout_order)
    return result



def seal():
    t,a,b=held_material()
    maps={s:select(s,"fresh")for s in EXTRA}
    initial,decks,end,truth,order=maps["eight"]
    assert len(decks)==9
    for name,(px,cards,target,answer,side) in maps.items():
        assert all(np.array_equal(x,y)for x,y in ((initial,px),(end,target),(side,order)))
        assert np.all(truth[::2]!=truth[1::2])
        assert np.array_equal(answer,1-truth if name=="reverse"else truth)
        for j,(draw,xy,desired) in enumerate(cards):
            assert np.array_equal(draw[::2],draw[1::2]) and np.array_equal(xy[::2],xy[1::2])
            if name in ("crowd","single","delay"):
                assert all(np.array_equal(x,y)for x,y in zip(decks[j],cards[j]))
            if j==0:assert np.array_equal(desired,truth)
    return dict(old=previous.both_decks(),practice=stamp(t),fresh=stamp(a),similar=stamp(b),
         seed=NEW,layout=FRESH,panels={s:fingerprint(v)for s,v in maps.items()})
