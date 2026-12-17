"""R3FIND. A request has zero, one or two answers on the same screen.

All three cases are present on EVERY test screen, before we know which
request will be made. Scene generation never reads the requested name.
Four histories per world for evaluation. Four pictures in practice.
"""
from pathlib import Path
from typing import NamedTuple
from functools import lru_cache
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from step_world import panels as base,case,dims,pools,paint,segments,fingerprint,unit,AT
from span_world import make as words,replace,donor,independent

CODE="R3FIND"
SALTS=(790049,323471)
N=96
STYLES=("plain","mixed","nearest","extra")
REPLIES=("left","right","upper","lower")


class Page(NamedTuple):
    pixels:torch.Tensor
    start:torch.Tensor
    places:torch.Tensor
    count:torch.Tensor
    sizes:torch.Tensor
    def proof(self):
        return fingerprint(self)


@lru_cache(None)
def book(held):
    shapes,_=pools("cpu",held)
    lines=segments("cpu")[torch.arange(5),shapes[:,:-1],shapes[:,1:]].amax(1)
    return shapes,unit(lines.flatten(1))


def change(s,d,used):
    # Held distractors often differ by just one vertical step. Never
    # create an unreported additional answer in the process.
    for inc in range(12):
        j=(d+inc)%6
        dy=1 if ((d+inc)//6)%2 else -1
        t=list(s)
        t[j]+=dy
        if 0<=t[j]<6 and tuple(t) not in used:
            return tuple(t)
    raise ValueError("No neighbouring option")


def draw(board,tiles,points,sizes,mode):
    options={} if mode=="nearest" else dict(align_corners=False)
    for size in sizes.unique().tolist():
        i,j=torch.where(sizes==size)
        x=tiles[i,j].permute(0,3,1,2)
        y=F.interpolate(x,(size,size),mode=mode,**options).permute(0,2,3,1).clamp(0.,1.)
        r=size//2
        for a,(b,(cx,cy)) in enumerate(zip(i.tolist(),points[i,j].tolist(),strict=True)):
            board[b,cy-r:cy+r+1,cx-r:cx+r+1]=y[a]
    return board


def gallery(w,salt,k,turn):
    assert k in STYLES and turn in (0,1,2)
    n=len(w.targets)
    groups=n//4
    ids=torch.arange(n)//4
    # Locate the three original pictures only in the simulator, prior
    # to generating any wording or applying a rule to their names.
    shown=w.events.pixels[::4,AT[2]].view(groups,15,3,15,3).transpose(1,2)
    shapes,library=book(True)
    value,index=(unit(dims(shown).flatten(2)) @ library.T).max(-1)
    assert value.min()>.9999
    source=shapes[index]
    raw=base(w,salt,2,"free")
    points=raw.centres[::4].long()
    paper=raw.pixels[::4].clone()
    for i,seq in enumerate(points.tolist()):
        for x,y in seq:
            paper[i,y-7:y+8,x-7:x+8]=.02
    assert not dims(paper).any()
    g=torch.Generator().manual_seed(78329+salt)
    order=torch.rand(groups,3,generator=g).argsort(1)
    count=(order+turn)%3
    sizes=11+2*torch.randint(5,(groups,7),generator=g)
    if k=="plain":
        sizes.fill_(15)
    turns=torch.randint(12,(groups,7),generator=g)
    rows=[]
    for i,series in enumerate(source.tolist()):
        used=set(map(tuple,series))
        assert len(used)==3
        drawings=[]
        for j,s in enumerate(series):
            for u in range(2):
                t=tuple(s) if u<count[i,j] else change(s,int(turns[i,2*j+u]),used)
                drawings.append(t)
                used.add(t)
        other=change(series[0],int(turns[i,-1]),used)
        rows.append(drawings+[other])
    images=paint(torch.tensor(rows),g)
    mode="nearest" if k=="nearest" else "bicubic" if k=="extra" else "bilinear"
    data=draw(paper,images,points,sizes,mode)
    return Page(data[ids],raw.hand,points[:,:6].reshape(groups,3,2,2).float()[ids],
                count[ids],sizes[ids])


def make_case(salt,n=N,lesson="free",style="bridge"):
    scene=case(salt,"carrier",n)
    examples,film,requests=words(scene,lesson,salt)
    w=replace(scene.w,requests[style])
    return scene._replace(w=w),examples,film


def train_scene(salt,n):
    assert n%3==0
    g=torch.Generator().manual_seed(salt)
    template,_=pools("cpu",False)
    first=torch.randint(len(template),(n,4),generator=g)
    rows=template[first]
    query=rows[:,0].clone()
    total=torch.randperm(n,generator=g)%3
    # The 4-picture teaching set contains unrelated practice patterns.
    # Held scenes are crowded with very near rivals.
    for j in range(4):
        same=rows[:,j].eq(query).all(1)
        change=same & (total<=j)
        rows[change,j,0]=(rows[change,j,0]+1)%6
        rows[total>j,j]=query[total>j]
    assert rows.eq(query[:,None]).all(-1).sum(1).eq(total).all()
    start=torch.rand(n,2,generator=g)*124+2
    grid=torch.tensor([[30,30],[93,30],[93,93],[30,93]])
    site=grid[torch.rand(n,4,generator=g).argsort(1)]+torch.randint(-13,14,(n,4,2),generator=g)
    sizes=15+2*torch.randint(2,(n,4),generator=g)
    anchor=paint(query,g)
    frame=draw(torch.full((n,128,128,3),.3),paint(rows,g),site,sizes,"bilinear")
    return anchor,frame,start,site[:,:2].float(),total


def axis(xy):
    return (xy[:,0]-xy[:,1]).abs().argmax(-1)


def ordered(xy):
    # Examiner's natural convention for the two possible answers.
    a=axis(xy)
    sort=xy[torch.arange(len(xy))[:,None],torch.arange(2)[None],a[:,None]].argsort(-1)
    return xy.gather(1,sort[:,:,None].expand(-1,-1,2))
