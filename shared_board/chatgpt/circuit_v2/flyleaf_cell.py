"""FLYLEAF. One numerical trace of emitted letters and a pre-commitment comparison.

The active contact sees no labels, history strings or candidate answers.
"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resonance_cell as rc
from byheart_cell import FIELDS,fit,predict,signals,COST

DROP=.25
LIMIT=12
WIDTH=rc.WIDTH
FIT=("early","recent","rotated","probability","seven")
ALL=(*FIT,"exchanged","always","never","original")


def blank(n):
    return np.zeros((n,WIDTH+1),dtype=np.float64)


def charged(n):
    x=blank(n)
    x[:,-1]=1.
    return x


def update(rails,x,text):
    """Advance across one turn. A separator only closes an active word."""
    assert x.shape==(WIDTH+1,) and np.isfinite(x).all()
    y=x.copy()
    z=np.ones(WIDTH)
    letters=False
    for c in text+" ":
        j=rc.letter(c)
        if j>=0:
            letters=True
            z=rc.propagate(rails,z,j)
        elif letters:
            rate=y[-1]
            y[:-1]+=rate*(z-y[:-1])
            y[-1]*=DROP
            letters=False
            z=np.ones(WIDTH)
    return y


def remember(rails,bank,outputs,decode):
    # Only the pieces the writer completed, no supplied semantic divisions.
    return np.stack([update(rails,s,decode(list(ids))) for s,ids in zip(bank,outputs,strict=True)])


def signature(rails,forecast):
    return np.stack([rc.probe(rails,v[:rc.CAP])[0] for v in forecast])


def alignment(stored,z):
    assert len(z)==len(stored) and z.shape[1]==stored.shape[1]==WIDTH
    return np.array([rc.signal(h,w) for h,w in zip(stored,z,strict=True)])


def current(x,banks,z,w):
    assert banks.shape==(len(x),WIDTH+1)
    vals=alignment(banks[:,:-1],z)
    u=signals(x,vals)
    assert u.shape==(len(x),15)
    return predict(u,np.asarray(w,dtype=np.float64)),vals


def preview(writer,stage):
    # Same recurrent body operating on its own provisional state, privately.
    # The unaltered question state remains available until the decision.
    from refrain_run import decode_batch
    y,s,_=stage
    obs,_=decode_batch(writer.reader,(y,s),writer.port.mask,None,LIMIT,True)
    steps=[len(v["ids"])+int(v["reason"]=="end") for v in obs]
    assert min(steps)>0 and max(steps)<=LIMIT
    return obs,steps


def choose(writer,stage,x,rails,history,w,open_page):
    obs,steps=preview(writer,stage)
    z=signature(rails,[r["text"] for r in obs])
    level,signal=current(x.numpy(),history,z,w)
    import torch
    see=torch.from_numpy(level>0.)
    return writer.admit(stage,see,open_page),level,signal,obs,steps


def matrix(rows):
    g=lambda k:np.asarray([r[k] for r in rows],dtype=np.float64)
    x=np.stack([g(k) for k in FIELDS],axis=1)
    return dict(early=signals(x,g("match")),recent=signals(x,g("recent")),
            rotated=signals(x,g("noise")),probability=signals(x,x[:,2]),
            seven=x,exchanged=signals(x,g("opposite")))


def calibrate(rows):
    features=matrix(rows)
    y=np.asarray([r["own"]-r["direct"] for r in rows],dtype=np.float64)
    return {k:fit(features[k],y).tolist() for k in FIT}


def decisions(rows,w):
    x=matrix(rows)
    out={k:predict(v,np.array(w[k if k!="exchanged" else "early"])) for k,v in x.items()}
    return dict(out,never=-np.ones(len(rows)),always=np.ones(len(rows)),
                original=np.array([r["current"] for r in rows]))
