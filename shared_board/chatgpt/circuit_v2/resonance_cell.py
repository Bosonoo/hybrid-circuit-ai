"""RESONANCE. Bounded electrical memory of letters the writer has emitted."""
import numpy as np

SEED=916273
WIDTH=64
KEEP=.96
CAP=16
TURN=17


def alphabet():
    rng=np.random.default_rng(SEED)
    return 2.*rng.integers(0,2,(26,WIDTH),dtype=np.int8)-1.


def letter(c):
    v=ord(c)
    if 65<=v<=90:
        return v-65
    if 97<=v<=122:
        return v-97
    return -1


def propagate(rails,z,k):
    # The first character starts on positive rails. No table of words.
    assert z.shape==(WIDTH,) and 0<=k<26
    return np.roll(z,1)*rails[k]


def append(rails,h,text,initial=False):
    """One prior emitted turn. A separator or end of turn completes a pulse."""
    h=h.copy()
    z=np.ones(WIDTH)
    active=False
    for c in text+" ":
        k=letter(c)
        if k>=0:
            nxt=propagate(rails,z,k)
            if not initial or not active:
                z=nxt
            active=True
        elif active:
            h=KEEP*h+(1.-KEEP)*z
            z=np.ones(WIDTH)
            active=False
    return h


def probe(rails,prefix,initial=False):
    """One ordinary unspoken prefix, capped before the first letter search."""
    assert len(prefix)<=CAP
    z=np.ones(WIDTH)
    active=False
    for n,c in enumerate(prefix,1):
        k=letter(c)
        if k>=0:
            nxt=propagate(rails,z,k)
            if not initial or not active:
                z=nxt
            active=True
        elif active:
            return z,n,0
    return (z if active else np.zeros(WIDTH)),len(prefix),int(len(prefix)==CAP)


def signal(h,z):
    assert h.shape==z.shape==(WIDTH,)
    denom=np.linalg.norm(h)*np.sqrt(WIDTH)
    return float((h @ z)/denom) if denom else 0.


def compare(rails,old,peer,prefix,initial=False):
    z,t,limit=probe(rails,prefix,initial)
    val=signal(old,z)
    sham=signal(old.copy(),z.copy())
    assert val==sham
    return dict(sim=val,noise=signal(old,np.roll(z,TURN)),sham=sham,exchanged=signal(peer,z),
                level=float(np.linalg.norm(old)),chars=t,cap=limit,empty=int(not np.any(z)))
