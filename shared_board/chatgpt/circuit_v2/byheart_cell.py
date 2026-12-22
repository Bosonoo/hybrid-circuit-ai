"""BYHEART. A weak memory of emitted pieces can modulate the existing inspection current."""
import numpy as np

WIDTH=64
ALPHABET=4096
SEED=6630107
K=.96
COST=.1
RIDGE=1.
FIELDS=("printed","permission","peak","gap","stop","collision","entropy")
FITS=("previous","aligned","mismatch","confidence")
MODES=(*FITS,"swapped","never","always")


def tables():
    g=np.random.default_rng(SEED)
    x=2.*g.integers(0,2,(ALPHABET,WIDTH),dtype=np.int8)-1.
    y=np.concatenate((np.arange(8),8+np.random.default_rng(SEED+1).permutation(ALPHABET-8)))
    return x,x[y]


def update(wires,activity,piece):
    assert activity.shape==(WIDTH,) and 8<=piece<ALPHABET
    return K*activity+(1.-K)*wires[piece]


def current(wires,activity,candidate):
    assert activity.shape==(WIDTH,) and (candidate==3 or 8<=candidate<ALPHABET)
    code=wires[candidate]
    denom=np.linalg.norm(activity)*np.sqrt(WIDTH)
    if candidate==3 or denom==0:
        return 0.
    return float((code @ activity)/denom)


def signals(x,score):
    assert x.ndim==2 and x.shape[1]==7 and score.shape==(len(x),)
    more=score[:,None]
    return np.concatenate((x,more,x*more),axis=1)


def fit(x,improvement):
    assert improvement.shape==(len(x),)
    y=improvement.astype(np.float64)-COST
    centre=x.mean(axis=0)
    scale=x.std(axis=0).clip(min=.00001)
    u=(x-centre)/scale
    weight=np.linalg.solve(u.T @ u+np.eye(u.shape[1])*RIDGE,u.T @ (y-y.mean()))/scale
    assert np.isfinite(weight).all()
    return np.append(weight,y.mean()-centre @ weight)


def features(mode,x,direct,wrong,twin):
    if mode=="previous":
        return x
    return signals(x,{"aligned":direct,"mismatch":wrong,"confidence":x[:,2],"swapped":twin}[mode])


def predict(x,weights):
    assert x.shape[1]+1==len(weights)
    return x @ weights[:-1]+weights[-1]
