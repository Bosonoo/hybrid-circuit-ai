"""Additional SCOREPOOL cross-check. Direct traversal of the principal setting.

Independent of bit-set constructions. Rebuild labels from the two training
courses, read intact numbers in a second way, visit permissible assignments
and count eight separate scalar failures of pooling at shared corners.
"""
from functools import cache
import struct

import numpy as np


def visit(n,edges,reverse=False,cap=16000):
    """Depth-first on the less convenient side, in a different order."""
    assert len(edges)<=255 and len(edges)==len(set(edges)) and cap>0
    # Forward search here fixes a column. The bitmap pass fixes a row.
    cells=[(r,c) if reverse else (c,r) for r,c in edges]
    choices=[tuple((1<<y,j) for j,(left,y) in enumerate(cells) if left==x)
             for x in range(n)]
    order=sorted(range(n),key=lambda x:(len(choices[x]),(x*7+4)%n,x))
    if reverse:
        choices=[q[::-1] for q in choices]

    @cache
    def extend(left):
        if not left:
            return True
        k=n-left.bit_count()
        return any((left&b) and extend(left^b) for b,_ in choices[order[k]])

    selected=bytearray(n)
    batch=bytearray()

    def walk(k,left):
        if not left:
            batch.extend(selected)
            if len(batch)>=n*cap:
                yield bytes(batch)
                batch.clear()
            return
        d=order[k]
        for b,idx in choices[d]:
            if (b&left) and extend(left^b):
                selected[d]=idx
                yield from walk(k+1,left^b)

    try:
        yield from walk(0,(1<<n)-1)
        if batch:
            yield bytes(batch)
    finally:
        extend.cache_clear()


def sources(n,edges,reverse,tick,cap=16000):
    a=np.array(edges,dtype=np.int16)
    for chunk in visit(n,edges,reverse,cap):
        tick()
        assigned=np.frombuffer(chunk,dtype=np.uint8).reshape(-1,n)
        inv=np.empty_like(assigned)
        missing=a[assigned,int(reverse)]
        inv[np.arange(len(assigned))[:,None],missing]=assigned
        rows,cols=(assigned,inv) if reverse else (inv,assigned)
        assert np.all(a[rows,0]==np.arange(n)) and np.all(a[cols,1]==np.arange(n))
        yield rows,cols


def dominated(a,b,h):
    # 23 components. Equality counts in the exact but not robust version.
    best=max(min(a[i]-a[h],b[i]-b[h]) for i in range(len(a)) if i!=h)
    return best>=0


def read_scalar(k):
    return struct.unpack(">f",int(k).to_bytes(4,"big"))[0]


def cross(c,table,io,folder,ordinary,predictions,reverse,tick):
    """Compute number of complete d=8 rectangles per assignment directly."""
    t=table
    labels={(x,y):[u,z] for (x,y,u),(r,q,z)
            in zip(c.decks(t,"left")[0],c.decks(t,"right")[0],strict=True)
            if u!=z and (r,q)==(x,y)}
    assert len(labels)==24
    blocks=[]
    for x,y,u,v,a,b in c.BLOCKS[t]:
        square=[(r,q) for r in (x,y) for q in (u,v)]
        blocks.append(square)
        assert all(set(labels[rc])=={a,b} for rc in square)
    edges=[tuple(p[:2])for p in c.decks(t,"left")[1]]
    seeds=sorted(c.STARTS,reverse=reverse)
    entries={}
    for r in io.load(folder+"logits"):
        if int(r["table"])==t and r["arm"] in ("left","right"):
            vec=[read_scalar(r[f"p{i}"]) for i in range(23)]
            entries[int(r["seed"]),r["arm"],int(r["index"])]=vec
    assert len(entries)==len(seeds)*230
    useful=np.zeros((len(seeds),115,115),dtype=bool)
    for p,seed in enumerate(seeds):
        for i,(x,_) in enumerate(edges):
            for j,(_,y) in enumerate(edges):
                if (x,y) not in labels:
                    continue
                yes=True
                for name,z in zip(("left","right"),labels[x,y],strict=True):
                    q=t,seed,name
                    ex=entries[seed,name,i]
                    ey=entries[seed,name,j]
                    answer=int(predictions[q+("physical",)][i,j])
                    missing=dominated(ex,ey,z)
                    if missing and 23 not in (ordinary[q][300+i],ordinary[q][300+j]):
                        assert z not in (ordinary[q][300+i],ordinary[q][300+j])
                    yes &= answer==z and missing
                useful[p,i,j]=yes
    counts=np.zeros((len(seeds),7),dtype=np.int64)
    for rows,cols in sources(23,edges,reverse,tick):
        cnt=np.zeros((len(seeds),len(rows)),dtype=np.int8)
        for block in blocks:
            yes=np.ones_like(cnt,dtype=bool)
            for x,y in block:
                yes&=useful[:,rows[:,x],cols[:,y]]
            cnt+=yes
        for p,b in enumerate(cnt):
            counts[p]+=np.bincount(b,minlength=7)
    return {s:tuple(map(int,counts[k])) for k,s in enumerate(seeds)}
