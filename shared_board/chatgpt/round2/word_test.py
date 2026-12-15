"""CW1. One timestep per word. Branching for measurement only."""
from pathlib import Path
import argparse
import sys
import hashlib
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_trials import PANELS,episodes,fingerprints
from word_sequence import physical,DECODE
from word_fit import STEPS,make,NAMES
from cascade_test import WORK,endpoint,clock,save_json


def step(net,p,state,sequence,quiet=0):
    x = torch.from_numpy(physical(sequence))
    if state is None:
        state = net.zero(x[0])
    for e in net.drive(x):
        state = net.step(state,e,p)
    if quiet:
        blank = net.drive(torch.zeros_like(x[:1]))[0]
        for _ in range(quiet):
            state = net.step(state,blank,p)
    return state


def answer(net,p,s,q,order=None):
    n,w = q.shape[1:]
    if order is None:
        copy = tuple(t.repeat_interleave(w,dim=0) if t is not None else None for t in s)
        full = q.reshape(len(q),-1)
        out = step(net,p,copy,full,DECODE)
        return net.read(out,p).reshape(n,w,-1)
    replies = []
    for j in range(w):
        chosen = q[:,np.arange(n),order[:,j]]
        s = step(net,p,s,chosen,DECODE)
        replies.append(net.read(s,p))
    a = torch.stack(replies,dim=1)
    return a[torch.arange(n)[:,None],np.argsort(order,axis=1)]


def predict(a):
    assert torch.isfinite(a).all()
    return a.argmax(-1).cpu().numpy().astype(int)


def pack(a):
    return "".join(str(x) for x in np.concatenate(a).ravel().tolist())


@torch.no_grad()
def run(net,seed,panel,draw=episodes):
    par = net.physical()
    items = draw(seed,panel)
    alt = {"C":"A","A":"C"}.get(panel)
    h = hashlib.blake2b(digest_size=12)
    scores,labels = {},[]
    for b,e in enumerate(items):
        fingerprints(h,e,panel)
        labels.append(e.y)
        st = step(net,par,None,e.tell,24 if panel=="T" else 0)
        states = {"full":st}
        if alt:
            other = draw(seed,alt)[b]
            assert np.array_equal(other.query,e.query)
            donor = step(net,par,None,other.tell)
            states.update(nodes=(donor[0],st[1]),whole=donor)
            if st[1] is not None:
                states["links"] = (st[0],donor[1])
        for k,z in states.items():
            y = answer(net,par,z,e.query,e.order if panel=="U" else None)
            scores.setdefault(k,[]).append(predict(y))
            if b==0 and k=="full":
                if panel=="U":
                    first = e.order[:,0]
                    ordinary = answer(net,par,z,e.query)
                    ix = (np.arange(len(first)),first)
                    torch.testing.assert_close(ordinary[ix],y[ix],atol=4.e-4,rtol=4.e-4)
                else:
                    first = np.zeros(len(e.y),np.int64)
                    y = y[:,0]
                bits = physical(e.tell)
                if panel=="T":
                    bits = np.concatenate([bits,np.zeros((24,)+bits.shape[1:],np.float32)])
                q = physical(e.query[:,np.arange(len(first)),first])
                x = np.concatenate([bits,q,np.zeros((DECODE,)+bits.shape[1:],np.float32)])
                reference = net(torch.from_numpy(x))
                chosen = y if y.ndim==2 else y[np.arange(len(first)),first]
                torch.testing.assert_close(chosen,reference,atol=4.e-4,rtol=4.e-4)
    return dict(inputs=h.hexdigest(),gold=pack(labels),answer={k:pack(v) for k,v in scores.items()})


def score(n,tag="CW1",factory=make,steps=STEPS,draw=episodes):
    print(clock(),tag,n,"testing")
    net,meta = endpoint(n,"cpu",tag,factory,steps)
    rows = {p:run(net,int(n[1]),p,draw) for p in PANELS}
    save_json(WORK/f"{tag}_{n}_result.json",dict(meta=meta,panels=rows))
    print(clock(),tag,n,"saved")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=NAMES)
    a = p.parse_args()
    torch.set_num_threads(1)
    for n in a.names:
        score(n)
