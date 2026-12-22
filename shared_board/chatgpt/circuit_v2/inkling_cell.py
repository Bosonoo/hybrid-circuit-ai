"""INKLING. Learn just a slope and a bias from earlier name attempts.

The selected two coefficients occupy their original rails in FLYLEAF.
No role, name, page, score or additional label is observed by the contact.
"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from byheart_cell import fit, COST
from flyleaf_cell import FIELDS

SEED=2408883
NAMES=("immediate","later")
CONTACTS=("match","peak","shuffle")
ARMS=(*CONTACTS,"original","fixed","zero","exchanged","always","never")


def train(rows,seed):
    # No feature computation on held stories. Same numerical ridge as FLYLEAF.
    names=[r for r in rows if r["event"] in NAMES]
    assert len(rows)==336 and len(names)==96
    y=np.array([r["own"]-r["direct"] for r in names],dtype=np.float64)
    permutation=np.random.default_rng(SEED+seed).permutation(len(y))
    weights={}
    for mode in CONTACTS:
        key="peak" if mode=="peak" else "match"
        x=np.array([[r[key]] for r in names],dtype=np.float64)
        w=fit(x,y[permutation] if mode=="shuffle" else y)
        assert w.shape==(2,) and np.isfinite(w).all()
        weights[mode]=w.tolist()
    return weights


def install(w):
    assert len(FIELDS)==7
    active=[0.]*16
    active[7],active[-1]=w["match"]
    return active


def compare(values,match,peak,other,original):
    def act(k,v):
        slope,bias=values[k]
        return int(slope*v+bias>0)
    return dict(match=act("match",match),peak=act("peak",peak),
        shuffle=act("shuffle",match),original=int(original),
        fixed=int(match<.5),zero=act("match",0.),exchanged=act("match",other),
        always=1,never=0)
