"""R3DC. Two competing targets, then one, then none. No metadata at inference."""
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_world import (N,Scene,layout,paths,camera,VECTORS,ALPHA,WAIT,answers,film)

SALTS=(603119,256729)
STATIC=("near","far","fork","sealed","empty")
ARCHIVE=("duel","lost","dark")
KINDS=(*STATIC,*ARCHIVE)
HOLD=(16,96,256)
TIMES=(4,16,32,64,96,256)


def race(salt,n=N):
    g=random.Random(659237+salt)
    length=31
    results={k:[[],[]] for k in ARCHIVE}
    positions=[]
    for j in range(n//2):
        a,b=g.randint(1,4),g.randint(1,4)
        c,d=g.randint(26,29),g.randint(26,29)
        road=([(x,b) for x in range(a,c)]+[(c,y) for y in range(b,d)]+
              [(x,d) for x in range(c,a,-1)]+[(a,y) for y in range(d,b,-1)])
        start=road.index((g.randint(11,19),d))
        short=g.randint(18,27)
        more=short+(j%8)+1
        assert 2*more<len(road)
        blank=np.ones((length,length),np.int8)
        for x,y in road:
            blank[y,x]=0
        for x in g.sample(range(a+2,c-1,2),4):
            blank[d-g.randint(1,6):d,x]=0
        turns=g.randint(0,3)
        flip=g.randint(0,1)
        def transform(z):
            return np.rot90(z[:,::-1] if flip else z,turns).copy()
        marker=np.zeros_like(blank)
        u,v=road[start]
        marker[v,u]=1
        y,x=np.argwhere(transform(marker))[0]
        positions.append((int(x),int(y)))
        choose=g.choice((-1,1))
        for twin,direction in enumerate((choose,-choose)):
            pair=blank.copy()
            x,y=road[(start-more*direction)%len(road)]
            pair[y,x]=2
            results["dark"][twin].append(transform(blank))
            results["lost"][twin].append(transform(pair))
            x,y=road[(start+short*direction)%len(road)]
            pair[y,x]=2
            results["duel"][twin].append(transform(pair))
    scenes={}
    for k,(one,two) in results.items():
        r=np.random.default_rng(928483+salt)
        board=np.stack(one+two)
        scenes[k]=Scene(camera(board,r,True),board,np.array(positions*2,dtype=np.int64),
                        np.stack([paths(x) for x in board]))
    for k,j in zip(ARCHIVE,ARCHIVE[1:]):
        assert ((scenes[k].photo!=scenes[j].photo).any(-1).sum((1,2))==1).all()
    return scenes


def collection(salt):
    return {**{k:layout(salt,k) for k in STATIC},**race(salt)}


if __name__=="__main__":
    torch.set_num_threads(1)
    for s in SALTS:
        scenes=collection(s)
        correct={}
        for k,w in scenes.items():
            label,_=answers(w.cell,w.depth)
            policy=label.int().argmax(-1).numpy()
            stats=[film(*row) for row in zip(w.cell,w.depth,w.start,policy,strict=True)]
            assert all(z["safe"] for z in stats)
            if k in ("duel","lost","fork"):
                assert all(z["exact"] for z in stats)
                correct[k]=np.array([z["action"] for z in stats])
                assert np.all(correct[k]!=np.roll(correct[k],N//2))
            distances=[z["distance"] for z in stats]
            print(s,k,min(distances),max(distances),w.proof())
        assert np.all(correct["duel"]!=correct["lost"])
