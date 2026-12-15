"""CA1R. Two independent changes in practice. No test generator here."""
import numpy as np
from cascade_data import HALF, BATCH, ORDERS, practice, keys, sensory, timeline

VERSIONS = ("CA1O","CA1D","CA1Q","CA1R")


def sample(seed,step,tag):
    assert tag in VERSIONS
    if step%2==0 or tag=="CA1O":
        return practice(seed,step)
    # Keep the same draws for key, colour, order and batch timing as O.
    # The third prefix in Q/R gets a parity adjustment. Only its last
    # bit can change except in the rare case of a collision.
    r = np.random.default_rng([903103, seed, step])
    n = BATCH
    idx = np.arange(n)
    ks = keys(r,n,True,False)
    colours = r.integers(3, size=(n,5))
    order = ORDERS[r.integers(6,size=n)]
    both = tag in ("CA1Q","CA1R")
    if both:
        ks[:,2,HALF:] = ks[:,0,HALF:]
        ks[:,2,HALF-1] ^= (ks[:,2].sum(1)%2).astype(np.int8)
        same = (ks[:,2]==ks[:,0]).all(1)
        ks[same,2,:2] ^= 1
    rows = sensory(ks,colours)
    rows[:,:3] = rows[idx[:,None],order]
    which = r.integers(2,size=n)
    gaps = tuple(int(j) for j in r.integers(1,4,size=3))
    pause = int(r.integers(0,7 if tag in ("CA1D","CA1R") else 3))
    if both:
        # The different ending of AV is often sufficient. BU and AU
        # cannot be distinguished by the ending. Every identifier is
        # queried with probability one third.
        third = np.random.default_rng([728193,seed,step]).integers(3,size=n)==2
        which[third] = 2
    return timeline(rows,ks[idx,which],colours[idx,which],gaps,True,pause)
