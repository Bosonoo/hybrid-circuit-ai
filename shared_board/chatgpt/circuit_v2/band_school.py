"""Same response labels as COMPARE. Change the density of practice spectra."""
import hashlib
import numpy as np
import torch
import compare_school as school


ORIGIN=23339053
RADIUS=.02
EACH=40


def exclude(prior,eligible,chosen,blocked):
    """Keep every allowable draw. Replace only aliases at float32 precision."""
    code=lambda i:prior[i].astype("<f4").tobytes()
    occupied=set()
    bad=[]
    chosen=chosen.copy()
    for j,i in enumerate(chosen):
        x=code(i)
        if x in blocked or x in occupied:
            bad.append(j)
        else:
            occupied.add(x)
    candidates=iter(eligible)
    for j in bad:
        for i in candidates:
            x=code(i)
            if x not in occupied and x not in blocked:
                occupied.add(x)
                chosen[j]=i
                break
        else:
            raise ValueError("insufficient independent colours")
    return chosen,len(bad)


def frontier(seed,n,training,blocked=None):
    assert training==(blocked is None)
    replacements=0
    rng=np.random.default_rng((school.TRAIN if training else ORIGIN)+seed)
    prior=school.previous(rng,320000)
    groups=[]
    for j,color in enumerate(school.SAMPLES):
        delta=(color-prior)@school.PROXY
        close=np.abs(np.abs(delta)-school.BAND)<=RADIUS
        for k in range(3):
            ok=np.flatnonzero(close&(school.target(delta)==k))
            assert len(ok)>=n,(j,k,len(ok),n)
            chosen=rng.choice(ok,n,replace=False)
            if blocked is not None:
                chosen,count=exclude(prior,ok,chosen,blocked)
                replacements+=count
            groups.append(prior[chosen])
    old=np.stack(groups,1).reshape(n*30,3)
    name=np.tile(np.arange(10).repeat(3),n)
    delta=(school.SAMPLES[name]-old)@school.PROXY
    assert np.all(school.target(delta)==np.arange(n*30)%3)
    assert np.all(np.abs(np.abs(delta)-school.BAND)<=RADIUS)
    return name,old,delta,replacements


def verify(sample,training):
    # The sample is the *earlier* paint and must never reproduce a named
    # preceding swatch. The proposed spectrum retains the original jitter.
    for rgb in school.SAMPLES:
        assert np.min(np.linalg.norm(sample-rgb,axis=1))>school.GAP-1.e-7
    if training is not None:
        codes=lambda a:set(map(bytes,a.astype("<f4")))
        assert codes(sample).isdisjoint(codes(training))


def batch(steps,seed):
    ordinary=school.batch(steps,seed)
    name,near,_,_=frontier(seed,steps,True)
    verify(near,None)
    # Every teacher set has two groups of 30, each exactly balanced over
    # offers and relations. Retain the original first group unchanged.
    old=ordinary[2].clone()
    old[:,50:]=torch.from_numpy(near.reshape(steps,30,3)).float()
    nominal=school.SAMPLES[name].reshape(steps,30,3)
    assert np.max(np.abs(ordinary[1][:,50:].numpy()-nominal))<=.001501
    return ordinary[:2]+(old,)+ordinary[3:]


def challenge(seed,training):
    blocked=set(map(bytes,training.astype("<f4")))
    name,old,delta,replacements=frontier(seed,EACH,False,blocked)
    assert len(set(zip(name,map(bytes,old.astype("<f4")))))==len(name)
    verify(old,training)
    n=len(name)
    tag=school.target(delta)
    test=[np.eye(2)[np.zeros(n,np.int64)],school.SAMPLES[name],old,np.ones((n,1))]
    rows=[torch.from_numpy(a.copy()).float() for a in test]
    want=[school.phrase(i,k) for i,k in zip(name,tag,strict=True)]
    return rows,want,delta,hashlib.sha256(old.astype("<f8").tobytes()).hexdigest(),replacements
