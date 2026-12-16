"""R3FLOOD. Generated optical boards. Distances exist only in this examiner."""
from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

N=96
LENGTH=13
TRAIN=6144
LIMIT=13
SALTS=(648553,997307)
KINDS=("near","deep","far","fork","sealed","empty")
INSPECT=(4,16,32,64,96)
VECTORS=((0,-1),(1,0),(0,1),(-1,0))
ARRIVE,WAIT=4,5
COLORS=np.array([[.87,.9,.82],[.09,.23,.31],[.97,.35,.08]],dtype=np.float32)
ALPHA="nrswth"


def fingerprint(*values):
    h=hashlib.blake2b(digest_size=16)
    for t in values:
        if isinstance(t,torch.Tensor):
            t=t.detach().cpu().numpy()
        h.update(str((t.shape,t.dtype)).encode())
        h.update(t.tobytes())
    return h.hexdigest()


def camera(board,r,same=False):
    n=len(board)//2 if same else len(board)
    shape=board[:n].shape+(3,)
    noise=r.uniform(-.035,.035,size=shape).astype(np.float32)
    if same:
        noise=np.concatenate([noise,noise])
    return torch.from_numpy(np.clip(COLORS[board]+noise,0.,1.))


def paths(board):
    # Independent breadth-first labels. More than one direction can be right.
    n=len(board)
    dist=np.full((n,n),-1,np.int16)
    q=deque((x,y) for y,x in np.argwhere(board==2))
    for x,y in q:
        dist[y,x]=0
    while q:
        x,y=q.popleft()
        for a,b in VECTORS:
            u,v=x+a,y+b
            if 0<=u<n and 0<=v<n and board[v,u]!=1 and dist[v,u]<0:
                dist[v,u]=dist[y,x]+1
                q.append((u,v))
    return dist


def answers(board,d):
    # Apply the same next-action loss at every possible valid cursor.
    n=board.shape[-1]
    around=np.pad(d,((0,0),(1,1),(1,1)),constant_values=-2)
    options=[(d>0)&(around[:,1+b:1+b+n,1+a:1+a+n]==d-1) for a,b in VECTORS]
    label=np.stack([*options,d==0,d<0],-1)
    mask=(board!=1)&(d<=LIMIT)
    assert label.any(-1).all()
    return torch.from_numpy(label),torch.from_numpy(mask)


def practice(seed,total=TRAIN):
    r=np.random.default_rng(155753+seed)
    size=(total,LENGTH,LENGTH)
    rate=r.uniform(.12,.52,size=(total,1,1))
    boards=(r.random(size)<rate).astype(np.int8)
    pick=r.integers(0,LENGTH,size=(2,total))
    for j in range(total):
        boards[j,*pick[:,j]]=2
        if j%11==0:
            boards[j][boards[j]==2]=0
    dist=np.stack([paths(field) for field in boards])
    choices,keep=answers(boards,dist)
    assert np.max(dist[keep.numpy()])==LIMIT
    return camera(boards,r),choices,keep


@dataclass
class Scene:
    photo: torch.Tensor
    cell: np.ndarray
    start: np.ndarray
    depth: np.ndarray

    def proof(self):
        return fingerprint(self.photo,self.cell,self.start,self.depth)


def ring(salt,sealed=False,count=N):
    # The start is at the foot of a loop. Both initial directions
    # look viable. Only two far-away gate pixels vary between twins.
    g=random.Random(salt+98723)
    n=29
    maps=[[],[]]
    starts=[]
    for j in range(count//2):
        left=g.randint(1,5)
        right=g.randint(23,27)
        high=g.randint(1,5)
        low=g.randint(23,27)
        mid=g.randint(11,17)
        cross=g.randint(12,16)
        goal=g.randint(9,19)
        board=np.ones((n,n),np.int8)
        board[high,left:right+1]=0
        board[low,left:right+1]=0
        board[high:low+1,left]=0
        board[high:low+1,right]=0
        board[high,goal]=2
        for x in (mid-3,mid+3):
            board[low-g.randint(1,4):low,x]=0
        orient=g.randrange(4)
        mirror=g.randrange(2)
        start=np.zeros_like(board)
        start[low,mid]=1
        def transform(z):
            return np.rot90(z[:,::-1] if mirror else z,orient).copy()
        y,x=np.argwhere(transform(start))[0]
        starts.append((int(x),int(y)))
        select=g.randrange(2)
        for t in range(2):
            copy=board.copy()
            if sealed:
                copy[cross,left]=copy[cross,right]=1
            else:
                copy[cross,(left,right)[t^select]]=1
            maps[t].append(transform(copy))
    data=np.stack(maps[0]+maps[1])
    return data,np.array(starts*2,dtype=np.int64)


def layout(salt,task,n=N):
    assert task in KINDS and n%2==0
    if task in ("fork","sealed"):
        maps,start=ring(salt,task=="sealed",n)
        # Use the same optical noise for a sealed and unsealed board.
        r=np.random.default_rng(194041+salt)
        rgb=camera(maps,r,True)
        if task=="fork":
            assert ((rgb[:n//2]!=rgb[n//2:]).any(-1).sum((1,2))==2).all()
        else:
            assert torch.equal(rgb[:n//2],rgb[n//2:])
    else:
        length,a,b={"near":(17,7,12),"deep":(25,17,25),"far":(37,34,53),
                    "empty":(17,-1,-1)}[task]
        r=np.random.default_rng(803473+salt+length)
        maps=[]
        start=[]
        for _ in range(n*20):
            board=(r.random((length,length))<r.uniform(.20,.37)).astype(np.int8)
            if task!="empty":
                board[tuple(r.integers(0,length,size=2))]=2
            d=paths(board)
            candidates=np.argwhere((d>=a)&(d<=b)&(board==0))
            if not len(candidates):
                continue
            y,x=candidates[r.integers(len(candidates))]
            maps.append(board)
            start.append((x,y))
            if len(start)==n:
                break
        assert len(maps)==n
        maps=np.stack(maps)
        start=np.array(start,np.int64)
        rgb=camera(maps,r)
    depth=np.stack([paths(x) for x in maps])
    d=depth[np.arange(n),start[:,1],start[:,0]]
    if task in ("sealed","empty"):
        assert (d==-1).all()
    elif task!="near":
        assert (d>LIMIT).all()
    return Scene(rgb,maps,start,depth)


def decode(code,n):
    assert len(code)==n*n and set(code)<=set(ALPHA)
    return np.fromiter((ALPHA.index(c) for c in code),dtype=np.int8).reshape(n,n)


def film(board,dist,origin,policy):
    x,y=origin
    d=int(dist[y,x])
    initial=int(policy[y,x])
    assert board[y,x]==0
    allowed=[i for i,(u,v) in enumerate(VECTORS) if 0<=x+u<len(board) and
             0<=y+v<len(board) and dist[y+v,x+u]==d-1] if d>0 else [WAIT]
    assert allowed
    first=initial in allowed
    moves=0
    stop=0
    crash=0
    seen=set()
    while (x,y) not in seen:
        seen.add((x,y))
        choice=policy[y,x]
        if choice>=4:
            stop=int(choice==ARRIVE and board[y,x]==2)
            break
        u,v=VECTORS[choice]
        x,y=x+u,y+v
        moves+=1
        if x<0 or y<0 or x>=len(board) or y>=len(board) or board[y,x]==1:
            crash=1
            break
    return dict(first=first,arrived=stop,exact=bool(stop and moves==d),crash=crash,
                still=initial==WAIT,safe=first if d<0 else stop,steps=moves,
                distance=d,at_target=(initial==ARRIVE),action=initial)


if __name__=="__main__":
    torch.set_num_threads(1)
    for salt in SALTS:
        for t in KINDS:
            scene=layout(salt,t)
            action,_=answers(scene.cell,scene.depth)
            route=action.int().argmax(-1).numpy()
            result=[film(*v) for v in zip(scene.cell,scene.depth,scene.start,route,strict=True)]
            assert all(v["safe"] for v in result)
            d=[v["distance"] for v in result]
            if t=="fork":
                assert all(r["action"]!=s["action"] for r,s in zip(result,result[N//2:]))
            print(salt,t,min(d),max(d),scene.proof(),flush=True)
