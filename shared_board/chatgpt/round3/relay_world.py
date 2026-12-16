"""R3DCR. Measure the range of the current with a folded one-cell track."""
from pathlib import Path
import sys

import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from steady_world import (N,Scene,paths,camera,answers,film,STATIC,ARCHIVE,TIMES,HOLD,collection)

SALTS=(471481,822349)


def track(salt):
    # Exactly two trials per length per salt. Two independent camera realizations.
    r=np.random.default_rng(salt+477121)
    n=19
    road=[]
    for i in range(9):
        line=list(range(1,n-1))
        if i%2:
            line.reverse()
        y=1+2*i
        road.extend((x,y) for x in line)
        if i<8:
            road.append((line[-1],y+1))
    screen=np.ones((n,n),np.int8)
    for x,y in road:
        screen[y,x]=0
    x,y=road[-1]
    screen[y,x]=2
    maps=[]
    starts=[]
    for i in range(N):
        distance=50+2*(i%(N//2))
        x,y=road[-1-distance]
        mark=np.zeros_like(screen)
        mark[y,x]=1
        flip=r.integers(2)
        angle=int(r.integers(4))
        def transform(m):
            return np.rot90(m[:,::-1] if flip else m,angle).copy()
        v,u=np.argwhere(transform(mark))[0]
        starts.append((int(u),int(v)))
        maps.append(transform(screen))
    board=np.stack(maps)
    photo=camera(board,r)
    d=np.stack([paths(m) for m in board])
    origin=np.array(starts)
    assert np.all(d[np.arange(N),origin[:,1],origin[:,0]]==50+2*(np.arange(N)%(N//2)))
    return Scene(photo,board,origin,d)


if __name__=="__main__":
    torch.set_num_threads(1)
    for s in SALTS:
        d=track(s)
        choices=answers(d.cell,d.depth)[0].int().argmax(-1).numpy()
        assert all(film(*z)["exact"] for z in zip(d.cell,d.depth,d.start,choices,strict=True))
        print(s,d.proof(),flush=True)
