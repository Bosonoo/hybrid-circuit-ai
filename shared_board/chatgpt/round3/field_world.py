"""An unmarked grey picture composed of disconnected and intersecting lines."""
from dataclasses import dataclass
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from ink_world import SIDE,SIZE,STEPS,checksum,turn

LIMIT=384
N=96
SALTS=(455923,978181)
PANELS=("open","box","mixed","blur","detail","empty")
TOUCH,LIFT,DONE=8,9,10
ALPHABET="0123456789x"


def polyline(vertices):
    result=[vertices[0]]
    for (x,y),(a,b) in zip(vertices,vertices[1:]):
        n=max(abs(a-x),abs(b-y))
        for i in range(1,n+1):
            result.append((round(x+i*(a-x)/n),round(y+i*(b-y)/n)))
    return result


def segment(r,kind,cx,cy):
    # Filled pixels belong to a single chart component. The painter
    # never receives a list of components, endpoints or their number.
    a,b=r.randint(5,8),r.randint(5,8)
    if kind=="box":
        vertices=[(-a,-b),(a,-b),(a,b),(-a,b),(-a,-b)]
    elif kind=="curve":
        # Rounded contours, held out entirely from training.
        angles=np.linspace(0,2*math.pi,97)
        vertices=[(round(a*math.cos(t)),round(b*math.sin(t))) for t in angles]
    elif kind=="open":
        if r.random()<.5:
            vertices=[(-a,b),(-a,-b),(0,-b),(0,b),(a,b),(a,-b)]
        else:
            vertices=[(-a,-b),(-a,0),(0,b),(a,0),(a,-b)]
    else:
        assert kind=="detail"
        if r.random()<.5:
            vertices=[(-a,-b),(a,b),(-a,b),(a,-b),(-a,-b)]
        else:
            vertices=[(-a,0),(0,0),(0,-b),(0,b),(0,0),(a,0)]
    k=r.randrange(8)
    location=[turn(q,k) for q in vertices]
    cells=polyline(location)
    return [(x+cx,y+cy) for x,y in cells],kind in ("box","curve")


@dataclass
class Deck:
    sensor: torch.Tensor
    pen: torch.Tensor
    components: torch.Tensor
    count: torch.Tensor
    loop: torch.Tensor

    def evidence(self):
        return checksum(*vars(self).values())


def make(salt,condition,n=N):
    assert condition in PANELS and n%2==0
    kind="mixed" if condition in ("blur","empty") else condition
    r=random.Random(948703+salt+2027*PANELS.index(kind))
    boxes=np.zeros((n,4,SIDE,SIDE),dtype=np.uint8)
    loop=np.zeros((n,4),dtype=bool)
    count=[]
    for i in range(n):
        total=2+i%3
        count.append(total)
        for j,region in enumerate(r.sample(range(4),total)):
            cx=12+(region%2)*24+r.randint(-1,1)
            cy=12+(region//2)*24+r.randint(-1,1)
            target=kind if kind!="mixed" else ("curve" if j==0 else r.choice(("open","box","curve")))
            draw,closed=segment(r,target,cx,cy)
            loop[i,j]=closed
            x,y=zip(*draw)
            assert min(x+y)>=1 and max(x+y)<SIDE-1
            boxes[i,j,y,x]=1
    assert boxes.sum(axis=1).max()==1
    ink=torch.from_numpy(boxes)
    light=ink.amax(1).float()
    if condition=="blur":
        g=torch.Generator().manual_seed(1601+salt)
        light=.54*light+.38*F.avg_pool2d(light[:,None],3,1,1)[:,0]+.06*torch.rand(light.shape,generator=g)
    if condition=="empty":
        light.zero_()
        ink.zero_()
        loop.fill(False)
        count=[0]*n
    origins=[(r.randrange(SIDE),r.randrange(SIDE)) for _ in range(n//2)]
    return Deck(light,torch.tensor(origins*2),ink,torch.tensor(count),torch.from_numpy(loop))


def codes(actions):
    return ["".join(ALPHABET[c] for c in row) for row in actions.tolist()]
