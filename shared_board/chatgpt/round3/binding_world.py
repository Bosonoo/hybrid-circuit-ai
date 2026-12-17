"""R3BIND. Visual association with a 32-value bottleneck and a later cue.

There is exactly one landmark in each occupied column. The queried
column comes AFTER the image is gone. The teacher is the only source of
labels and never gives the row or a matching individual peak to the model.
"""
import itertools
import numpy as np
import torch

CODE="R3BIND"
TAGS=tuple(f+"PE"+str(i) for i in range(1,4) for f in "CG")
STYLES=("wide","close","triple","six","shared","counterexample","over")
SALTS=(665111,812921)
GROUPS=256


def rectangles(style):
    # Withhold complete sets of both pairings and both instructions.
    out=[]
    for (a,b),(c,d) in itertools.product(itertools.combinations(range(16),2),repeat=2):
        nearby=min(b-a,d-c)<=2
        held=(a*17+b*13+c*7+d)%4==0
        key="close" if nearby else "wide" if held else "practice"
        if style==key:
            out.append(([a,b],[c,d]))
    return np.array(out)


def data(style,salt=0):
    assert style in ("practice",*STYLES)
    if style=="counterexample":
        # These particular cyclic permutations have the same xy moment.
        return torch.tensor([[0,1,2],[0,1,2]]),torch.tensor([[1,2,0],[2,0,1]])
    if style in ("practice","close","wide"):
        q=rectangles(style)
        x,y=q[:,0],q[:,1]
    else:
        n={"triple":3,"six":6,"shared":6,"over":12}[style]
        r=np.random.default_rng(790411+salt+STYLES.index(style)*137)
        x=r.random((GROUPS,16)).argsort(1)[:,:n]
        y=r.random((GROUPS,16)).argsort(1)[:,:n]
        if style=="shared":
            # Repeating rows still leave a unique answer at each column.
            # This is a deliberately hard case for a row-wise centroid.
            y[:,3:]=y[:,:3]
    # Opposed readings of otherwise identical rows and columns.
    twin=np.roll(y,1,axis=1)
    assert (twin!=y).all()
    u=np.repeat(x,2,axis=0)
    v=np.stack((y,twin),1).reshape(u.shape)
    return torch.from_numpy(u.copy()).long(),torch.from_numpy(v.copy()).long()


def visual(x,y):
    p=torch.zeros(len(x),256)
    p.scatter_(1,x+y*16,1./x.shape[1])
    assert torch.allclose(p.sum(-1),torch.ones(len(x)))
    return p.view(-1,16,16)


def conditions():
    for k in STYLES:
        for s in ((0,) if k in ("wide","close","counterexample") else SALTS):
            yield k,s
