"""STORYGLASSR. One scalar from the current question. No page or answer at decision."""
from pathlib import Path
import sys
import re
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyglass_cell as previous

SALT=52682821
FEE=.1
RIDGE=1.


def words(q):
    return set(re.findall("[a-z]+",q.lower()))


def current(qs,vocab):
    rows=np.array([[int(w in keys) for w in vocab] for keys in map(words,qs)],np.float64)
    return rows/np.maximum(1.,np.linalg.norm(rows,axis=1,keepdims=True))


def learn(qs,gain,seed):
    assert len(qs)==len(gain)
    vocab=sorted(set().union(*map(words,qs)))
    x=current(qs,vocab)
    assert x.shape==(len(qs),len(vocab))
    shuffled=np.random.default_rng(SALT+seed).permutation(len(qs))
    y=np.array([gain,gain[shuffled]],np.float64).T-FEE
    w=np.linalg.solve(x.T @ x+RIDGE*np.eye(x.shape[1]),x.T @ y)
    assert w.shape==(len(vocab),2) and np.isfinite(w).all()
    return dict(vocab=vocab,weights=w.tolist())


def accept(qs,table,previous):
    """Either drive can veto optional reading. No hidden selection of an answer."""
    assert len(previous)==len(qs)
    levels=current(qs,table["vocab"]) @ np.array(table["weights"])
    updated=[]
    for (g,sham),o in zip(levels,previous,strict=True):
        updated.append(dict(o,choose=float(min(o["choose"],g)),raw=o["choose"],
             request=float(g),joint_simple=float(min(o["agreement"],g)),
             sham_gate=float(min(o["choose"],sham))))
    return updated
