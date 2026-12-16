"""R3O. The simulator and examiner. None of the paths reach the policy."""
from dataclasses import dataclass
import hashlib
import random

import numpy as np
import torch
from torch.nn import functional as F

SIDE = 48
SIZE = SIDE**2
HORIZON = 150
PATH = 96
DECK = 128
SALTS = (427351, 187987)
KINDS = ("open", "closed", "slope", "style", "slip", "blank")
STEPS = ((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))
TOUCH, STOP = 8, 9


def checksum(*parts):
    h = hashlib.blake2b(digest_size=16)
    for v in parts:
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def turn(p, sector):
    x,y = p
    if sector >= 4:
        x = -x
    for _ in range(sector % 4):
        x,y = -y,x
    return x,y


def stroke(rng, kind, segments, start=None):
    # Open paths are self-avoiding. Adjacent corners are separated
    # by at least four steps. Practice has no completed loops or slopes.
    for _ in range(12000):
        x,y = start or (0,0)
        line = [(x,y)]
        if kind == "closed":
            a,b = rng.randint(6,17),rng.randint(6,17)
            way = rng.randrange(4)*2
            sign = rng.choice((-1,1))
            for i,n in enumerate((a,b,a,b)):
                u,v = STEPS[(way+i*2*sign)%8]
                for _ in range(n):
                    x,y = x+u,y+v
                    line.append((x,y))
        elif kind == "slope":
            w = rng.randrange(8)
            rise = rng.choice((3,4,5))
            sign = rng.choice((-1,1))
            for i in range(segments):
                run = rng.randint(7,9)
                x,y = line[-1]
                for j in range(1,run+1):
                    u,v = turn((j,sign*round(rise*j/run)),w)
                    line.append((x+u,y+v))
                sign = -sign
        else:
            d = rng.randrange(8)
            dirs = []
            for j in range(segments):
                if j:
                    d = (d+rng.choice((-2,-2,-1,1,2,2)))%8
                dirs.append(d)
                u,v = STEPS[d]
                for _ in range(rng.randint(4,10)):
                    x,y = x+u,y+v
                    line.append((x,y))
            if len(set(line)) != len(line):
                continue
            bad = False
            for i,(x,y) in enumerate(line):
                if any(abs(x-a)<=2 and abs(y-b)<=2 for a,b in line[:max(0,i-5)]):
                    bad = True
                    break
            if bad:
                continue
        X,Y = zip(*line)
        if start is None:
            xmax,xmin,ymax,ymin = max(X),min(X),max(Y),min(Y)
            if max(xmax-xmin,ymax-ymin)>SIDE-9:
                continue
            dx,dy = rng.randint(4-xmin,SIDE-5-xmax),rng.randint(4-ymin,SIDE-5-ymax)
            line = [(x+dx,y+dy) for x,y in line]
        elif min(min(X),min(Y)) < 3 or max(max(X),max(Y)) >= SIDE-3:
            continue
        assert 2 <= len(line) <= PATH
        return line
    raise RuntimeError("Path generator failed")


@dataclass
class Panel:
    photo: torch.Tensor
    start: torch.Tensor
    paths: torch.Tensor
    lengths: torch.Tensor
    mark: torch.Tensor
    slips: torch.Tensor
    truth: torch.Tensor

    def key(self):
        return checksum(*vars(self).values())

    def to(self,dev):
        return type(self)(*(v.to(dev) for v in vars(self).values()))


def display(lines,cursors,slips,style,seed):
    n=len(lines)
    photo=torch.zeros(n,2,SIDE,SIDE)
    times=torch.full((n,SIZE),PATH+1,dtype=torch.long)
    trajectory=torch.tensor([p+[p[-1]]*(PATH-len(p)) for p in lines])
    lengths=torch.tensor([len(p) for p in lines])
    flat=trajectory[:,:,1]*SIDE+trajectory[:,:,0]
    time=torch.arange(PATH)[None].expand(n,-1)
    times.scatter_reduce_(1,flat,time,reduce="amin")
    photo[:,0]=(times<PATH).view(n,SIDE,SIDE)
    photo[:,1].view(n,-1).scatter_(1,flat[:,:1],1.)
    target=photo[:,0].clone()
    g=torch.Generator().manual_seed(seed)
    if style=="lesson":
        photo[:,0]*=.72+.28*torch.rand(n,1,1,generator=g)
    elif style=="style":
        original=photo[:,:1]
        softened=F.avg_pool2d(original,3,1,1)
        photo[:,:1]=.51*original+.40*softened+.067*torch.rand(original.shape,generator=g)
        photo[:,1]*=.8
    elif style=="blank":
        photo.zero_()
        target.zero_()
    return Panel(photo,torch.tensor(cursors),trajectory,lengths,times,
                 torch.tensor(slips),target)


def practice(seed,count=4096):
    rng=random.Random(396433+seed)
    lines=[stroke(rng,"lesson",rng.randint(1,3)) for _ in range(count)]
    loc=[(rng.randrange(SIDE),rng.randrange(SIDE)) for _ in lines]
    return display(lines,loc,[(0,0)]*count,"lesson",115249+seed)


def held(salt,style,n=DECK):
    assert n%2==0 and style in KINDS
    shape="open" if style in ("style","slip","blank") else style
    main=random.Random(107033+salt+100*("open","closed","slope").index(shape))
    if shape=="open":
        # Two halves share both motor and retinal origin. Avoid accidentally
        # similar paths that might be successes under the spatial tolerance.
        left,right,cursors=[],[],[]
        for _ in range(n//2):
            origin=(main.randint(16,31),main.randint(16,31))
            a=stroke(main,shape,main.randint(4,7),origin)
            close={(x+u,y+v) for x,y in a for u,v in ((0,0),(1,0),(-1,0),(0,1),(0,-1))}
            while True:
                b=stroke(main,shape,main.randint(4,7),origin)
                if sum(q in close for q in b)<.3*len(b):
                    break
            left.append(a)
            right.append(b)
            cursors.append((main.randrange(SIDE),main.randrange(SIDE)))
        lines=left+right
        loc=cursors*2
    else:
        lines=[stroke(main,shape,4) for _ in range(n)]
        loc=[(main.randrange(SIDE),main.randrange(SIDE)) for _ in lines]
    slips=[main.choice(((2,0),(-2,0),(0,2),(0,-2))) for _ in lines]
    return display(lines,loc,slips,style,salt)
