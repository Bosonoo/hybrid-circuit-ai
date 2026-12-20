"""SIGNPOST. A small simulated desk and an outcome only its examiner can assign.

A first click happens before its consequence is shown. The next option
positions are independent of the first positions and the answer.
"""
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from district_world import PATTERN,SPOTS,POWER,WIDTH,HEIGHT

SALT=7190459
PANEL=("single","delay","twins","crowd","reverse")
COUNT=128
PRACTICE=4096
CAP=14
RADIUS=2.5
BATCH=64
POS=np.array([0,0,0,0,0,1,0,0,1,1,0,1,0,1,0],np.uint8).reshape(5,3)
NEG=PATTERN["X"]//255
FEEDBACK=np.stack((NEG,POS))
CHECK_X,CHECK_Y=SPOTS[0]
QX,QY=SPOTS[1]
# Left and right stay in separate half fields. Button centres move between trials.
SHIFT=10


def stamp(*xs):
    h=sha256()
    for a in xs:
        h.update(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes())
    return h.hexdigest()


def material():
    rng=np.random.default_rng(SALT)
    raw=rng.integers(2,size=(22000,25),dtype=np.uint8)
    number=raw.sum(1)
    raw=raw[(number>=9)&(number<=16)]
    unique,ix=np.unique(raw,axis=0,return_index=True)
    assert len(ix)>12000
    raw=raw[np.sort(ix)]
    train=raw[:PRACTICE]
    choices=raw[PRACTICE:PRACTICE+COUNT*5*2].reshape(COUNT,5,2,25)
    used=set(a.tobytes() for a in raw)
    # Twin drawings differ by moving a single bright point.
    rivals=[]
    for a in raw[-COUNT:]:
        for _ in range(100):
            b=a.copy()
            b[rng.choice(np.where(a==1)[0])]=0
            b[rng.choice(np.where(a==0)[0])]=1
            if b.tobytes() not in used:
                used.add(b.tobytes())
                rivals.append(np.stack((a,b)))
                break
        else:
            raise AssertionError("twin deck")
    rivals=np.stack(rivals)
    joint=np.concatenate((train,choices.reshape(-1,25),rivals.reshape(-1,25)))
    assert len(np.unique(joint,axis=0))==len(joint)
    assert (np.count_nonzero(rivals[:,0]!=rivals[:,1],axis=-1)==2).all()
    return train,choices,rivals


def layout(r,n):
    return r.integers([[-6,-4],[-6,-4]],[[7,5],[7,5]],size=(n,2,2))+np.array([[13,25],[50,25]])


def make(kind):
    assert kind in PANEL
    train,choices,rivals=material()
    rng=np.random.default_rng(SALT+SHIFT)
    first=rivals if kind=="twins" else choices[:,0]
    n=COUNT
    # Always take all draws so that the other panels have identical geometry.
    loc=layout(rng,n)
    end=layout(rng,n)
    for _ in range(25):
        still=(np.abs(loc-end).sum(2)==0).any(1)
        if not still.any():
            break
        end[still]=layout(rng,still.sum())
    assert not (np.abs(loc-end).sum(2)==0).any()
    locs=[loc]+[layout(rng,n) for _ in range(4)]
    initial=rng.integers([1,1],[63,35],size=(n,2))
    # The two histories have opposite intended pictures, everything else shared.
    first_true=rng.integers(2,size=n)
    extra=rng.integers(2,size=(n,4))
    def twins(x):
        return x.repeat(2,axis=0)
    truth=twins(first_true) ^ (np.arange(n*2)%2)
    cards=[(twins(first),twins(loc),truth)]
    if kind=="crowd":
        cards.extend((twins(choices[:,j+1]),twins(locs[j+1]),twins(extra[:,j])) for j in range(4))
    elif kind=="reverse":
        cards.append((twins(first),twins(locs[1]),1-truth))
    target=1-truth if kind=="reverse" else truth
    layout_order=twins(rng.integers(0,2,size=n))
    result=(twins(initial),cards,twins(end),target,layout_order)
    return result


def fingerprint(world):
    p,decks,end,truth,order=world
    return stamp(p,*[x for row in decks for x in row],end,truth,order)


def lock():
    train,held,twins=material()
    return dict(practice=stamp(train),new=stamp(held),close=stamp(twins),count=COUNT,
        cap=CAP,salt=SALT,radius=RADIUS,marks=stamp(FEEDBACK),
        **{k:fingerprint(make(k)) for k in PANEL})


def generate(train,r):
    # Compressed demonstrations. One selected appearance and its visual
    # consequence, then only later target-side labels. No outcome label.
    index=r.integers(len(train),size=(BATCH,8))
    while True:
        conflict=(np.diff(np.sort(index,1),axis=1)==0).any(1)
        if not conflict.any():
            break
        index[conflict]=r.integers(len(train),size=(int(conflict.sum()),8))
    idx=index.reshape(BATCH,4,2).transpose(1,0,2)
    pairs=train[idx]
    original=r.integers(2,size=(4,BATCH))
    selected=r.integers(2,size=(5,BATCH))
    order=r.integers(2,size=(6,BATCH))
    stimulus=pairs[[0,1,2,3,0]]
    probe=pairs[[0,1,2,3,0,0]].copy()
    rev=order==1
    probe[rev]=probe[rev][:,::-1]
    choices=np.concatenate((original,1-original[:1]))
    targets=np.concatenate((original,original[:1],1-original[:1]))^order
    picked=stimulus[np.arange(5)[:,None],np.arange(BATCH),selected]
    flashes=FEEDBACK[(choices==selected).astype(int)].reshape(5,BATCH,-1)
    return picked,flashes,probe,targets


def frame(cursor,down,art=None,at=None,active=None,flash=None,question=True):
    n=len(cursor)
    rgb=np.zeros((n,HEIGHT,WIDTH,3),np.uint8)
    if art is not None:
        assert art.shape==(n,2,25) and at.shape==(n,2,2)
        rows=np.flatnonzero(active)
        if question:
            rgb[rows,QY:QY+5,QX:QX+3,2]=PATTERN["?"]
        else:
            rgb[rows,QY:QY+5,QX:QX+3,2]=PATTERN["~"]
        for j in (0,1):
            x,y=at[rows,j].T
            xx=x[:,None,None]+np.arange(-3,4)[None,None,:]
            yy=y[:,None,None]+np.arange(-3,4)[None,:,None]
            rgb[rows[:,None,None],yy,xx,2]=255
            rgb[rows[:,None,None],yy[:,1:-1],xx[:,:,1:-1],2]=art[rows,j].reshape(-1,5,5)*255
    if flash is not None:
        assert art is None
        rgb[:,CHECK_Y:CHECK_Y+5,CHECK_X:CHECK_X+3,2]=flash*255
    rgb[np.arange(n),cursor[:,1],cursor[:,0],1]=np.where(down,160,255)
    return rgb


def advance(xy,down,signal):
    assert signal.shape==(len(xy),3) and np.isfinite(signal).all()
    assert np.max(np.abs(signal))<=1.00001
    z=xy+np.rint(POWER*signal[:,:2]).astype(np.int64)
    pos=np.clip(z,[0,0],[WIDTH-1,HEIGHT-1])
    press=signal[:,2]>=np.where(down,.35,.65)
    return pos,press


def score_position(coords,xy):
    distance=np.linalg.norm(coords-xy[:,None,:],axis=-1)
    chosen=np.argmin(distance,axis=1)
    return np.where(distance.min(1)<=RADIUS,chosen,-1)
