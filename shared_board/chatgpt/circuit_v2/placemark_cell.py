"""PLACEMARK. Remember two short electrical signs and compare with a tentative reply."""
import numpy as np
import torch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from resonance_cell import letter,alphabet
from frontispiece_cell import relay

SEED=622814
W=16
L=32
ACTIVE=3*W
FIRST=ACTIVE+1
LAST=ACTIVE+2
KNOWN=ACTIVE+3
SIZE=ACTIVE+4
COST=.1
RIDGE=10.
FIT=("full","cue","agree","shuffle")
ROUTES=(*FIT,"reverse","peer","blank_trace","early","fixed","never","always")
TARGETS=("name","item","place","ending")


def propagate(rails,z,k):
    # Same recurrence as RESONANCE, here on 16 signed contacts per trace.
    assert z.shape==(W,) and 0<=k<26
    return np.roll(z,1)*rails[k]


def initial():
    x=np.zeros(SIZE,dtype=np.float64)
    x[2*W:3*W]=1.
    return x


def charge(source,x,text):
    """Consume visible emissions in order, even if they span several calls."""
    assert x.shape==(SIZE,) and source.shape==(26,W)
    z=x.copy()
    current=z[2*W:3*W]
    for ch in text:
        v=letter(ch)
        if v>=0:
            current[:]=propagate(source,current,v) if z[ACTIVE] else source[v]
            z[ACTIVE]=1.
            z[KNOWN]=1.
            continue
        if z[ACTIVE]:
            z[ACTIVE]=0.
            if not z[FIRST]:
                z[:W]=current
                z[FIRST]=1.
        if ch in ".?!" and z[KNOWN] and not z[LAST]:
            z[W:2*W]=current
            z[LAST]=1.
    return z


def history(reader,docs):
    """Restore only from what was actually emitted, never the requested target."""
    a=alphabet()[:,:W]
    records=[]
    for b in docs:
        state=initial()
        for k in ("opening","story"):
            if k in b:
                text=reader.decode(b[k]["ids"])
                assert text==b[k]["text"]
                state=charge(a,state,text+" ")
        records.append(state)
    return np.stack(records)


def topic(net,questions):
    q=net.signals(questions)
    mean=q.sum(1)/questions[:,:,-1:].sum(1).clamp_min(1.)
    peak=q.max(1).values
    return net.topic(torch.cat((q[:,0],peak,mean),-1)).tanh().double().numpy()


def sign(guess):
    a=alphabet()[:,:W]
    out=np.zeros(W)
    for c in guess[:relay.rc.CAP]:
        k=letter(c)
        if k>=0:
            out=propagate(a,out,k) if out.any() else a[k]
        elif out.any():
            break
    return out


def compare(memory,guess):
    z=np.stack([sign(r["text"]) for r in guess])
    assert len(z)==len(memory) and memory.shape[1]==SIZE
    return np.einsum("nik,nk->ni",memory[:,:2*W].reshape(-1,2,W),z)/W


def matrix(q,s,mode):
    assert q.shape==(len(s),L) and s.shape==(len(q),2)
    if mode=="cue":
        return q
    if mode=="agree":
        return s
    return np.concatenate((q,s,(q[:,:,None]*s[:,None,:]).reshape(len(s),-1)),1)


def ridge(x,y):
    mu=x.mean(0)
    sigma=x.std(0).clip(min=1.e-5)
    v=(x-mu)/sigma
    b=np.linalg.solve(v.T @ v+RIDGE*np.eye(v.shape[1]),v.T @ (y-y.mean()))/sigma
    result=np.append(b,y.mean()-mu @ b)
    assert np.isfinite(result).all()
    return result


def learn(q,s,tasks,utility,i):
    assert len(q)==len(s)==len(tasks)==len(utility)==192
    rng=np.random.default_rng(SEED+i)
    z=s.copy()
    for k in TARGETS:
        ids=np.where(np.array(tasks)==k)[0]
        assert len(ids)==48
        z[ids]=s[rng.permutation(ids)]
    fitted={k:ridge(matrix(q,z if k=="shuffle" else s,k),utility-COST) for k in FIT}
    assert [len(fitted[k]) for k in FIT]==[99,33,3,99]
    return fitted


def contact(weights,q,s):
    v=np.tanh(matrix(q,s,"full") @ weights[:-1]+weights[-1])
    assert np.isfinite(v).all()
    return v


def control(weights,q,s,peer,early):
    scores={k:np.tanh(matrix(q,s,k) @ weights[k][:-1]+weights[k][-1]) for k in FIT}
    w=weights["full"]
    scores.update(reverse=contact(w,q,s[:,::-1]),peer=contact(w,q,peer),
       blank_trace=contact(w,q,np.zeros_like(s)),early=early,fixed=.5-s[:,0],
       never=-np.ones(len(q)),always=np.ones(len(q)))
    assert tuple(scores)==ROUTES
    return scores
