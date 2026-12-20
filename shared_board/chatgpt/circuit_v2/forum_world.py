"""New paired screens and an interruption for the regional activity test."""
import numpy as np
from compass_world import d,make,Display,PANELS

SEED=6834961
FRESH=("fresh","reverse","aside","aside_reverse")
POSITIVE=("regular","swapped","moved","obscured","long","added",*FRESH)
TESTS=(*PANELS,*FRESH)
CONTROL=("regular","swapped","fresh","reverse","aside","aside_reverse")
DONORS={"swapped":"regular","reverse":"fresh","aside_reverse":"aside"}


def scene(deck):
    assert deck in TESTS
    if deck not in FRESH:
        return make(deck)
    data=d.choose(np.random.default_rng(SEED),d.TEST_PAIRS,"regular")
    xy=np.random.default_rng(SEED+1).integers(2,size=(d.TEST_PAIRS,2,2))*2-1
    data["positions"]=d.BUTTONS+np.repeat(xy*np.array([5,3]),2,axis=0)
    n=len(data["answer"])
    t=data["tracks"].shape[1]
    if deck in DONORS:
        data["marks"][:,t:,3:]=data["marks"][:,t:,3:][:,:,::-1].copy()
        data["side"]=1-data["side"]
    if deck.startswith("aside"):
        # Both the role and the symbol in this hypothetical change are
        # sampled independently of the forthcoming question and answer.
        hidden=np.random.default_rng(SEED+2).integers(4,size=d.TEST_PAIRS)
        role=np.random.default_rng(SEED+3).integers(2,size=d.TEST_PAIRS)
        for k in range(n):
            label="AB"[role[k//2]]+"~"+d.LETTERS[hidden[k//2]]
            data["marks"][k,12:15,:3]=np.stack([d.PATTERN[c] for c in label])
    data["permit"]=np.ones((n,d.TALK),bool)
    legend=np.full((n,2),-1)
    for j,c in enumerate(d.LETTERS):
        legend[(data["marks"][:,t,3:]==d.PATTERN[c]).all((2,3))]=j
    data["legend"]=legend
    assert (legend>=0).all() and (legend[np.arange(n),data["side"]]==data["answer"]).all()
    return data


def lock():
    return {k:d.proof(scene(k)) for k in TESTS}
