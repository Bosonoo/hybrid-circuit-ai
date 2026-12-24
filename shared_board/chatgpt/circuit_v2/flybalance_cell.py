"""FLYBALANCE. Offline weighted and unweighted endpoint controls, no reordering."""
from pathlib import Path
import sys
import random
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flymap_cell as old

ARMS=("balance","weights","inputs")


def disturb(m,seed,d,arm):
    """Swap edges in-place. Compensate a difference via intact positive contacts."""
    assert arm in ARMS and seed in (1,2,3)and d in (0,1)
    rng=random.Random(7633727+31*seed+191*d)
    z=m.copy()
    assert (m>=0).all() and m.dtype==np.int64
    cells=[tuple(map(int,v))for v in np.argwhere(m>0)]
    changes=touches=0
    for _ in range(256*len(cells)):
        i,j=rng.sample(range(len(cells)),2)
        flip=arm=="balance"and rng.randrange(2)==1
        (r,c),(s,b)=cells[i],cells[j]
        if r==s or c==b:continue
        a=z
        if flip:
            a=z.T
            r,c,s,b=c,r,b,s
        u,v=int(a[r,c]),int(a[s,b])
        assert min(u,v)>0
        if arm=="weights":
            left=min(u,v)
            right=min(int(a[r,b]),int(a[s,c]))
            if not right:continue
            x=rng.randint(1-left,right-1)
            if not x:continue
            a[r,c]+=x
            a[s,b]+=x
            a[r,b]-=x
            a[s,c]-=x
            changes+=1
            continue
        if a[r,b] or a[s,c]:continue
        if arm=="balance"and u!=v:
            give,take=(b,c)if u>v else(c,b)
            need=abs(u-v)
            choices=[k for k in range(len(a))if k!=r and k!=s and a[k,give]>1 and a[k,take]]
            if sum(int(a[k,give])-1 for k in choices)<need:continue
            rng.shuffle(choices)
            for k in choices:
                x=min(int(a[k,give])-1,need)
                a[k,give]-=x
                a[k,take]+=x
                touches+=1
                need-=x
                if need==0:break
            assert need==0
        a[r,c]=a[s,b]=0
        a[r,b]=u
        a[s,c]=v
        cells[i],cells[j]=((b,r),(c,s))if flip else((r,b),(s,c))
        changes+=1
    assert (z>=0).all() and set(cells)==set(map(tuple,np.argwhere(z>0)))
    for axis in (0,1):
        assert np.array_equal((z>0).sum(axis),(m>0).sum(axis))
        if axis or arm!="inputs":assert np.array_equal(z.sum(axis),m.sum(axis))
    if arm=="inputs":assert np.array_equal(np.sort(m,axis=1),np.sort(z,axis=1))
    if arm=="weights":assert np.array_equal(z>0,m>0)
    info=old.describe(m,z,changes)
    positive=z>0
    info.update(compensations=touches,off_support=int(m[~positive].sum()),
                incoming=int(np.abs(z.sum(1)-m.sum(1)).max()),
                outgoing=int(np.abs(z.sum(0)-m.sum(0)).max()),
                moved=int(np.abs(m-z).sum()//2),send_degree=int(((m>0).sum(0)!=positive.sum(0)).sum()),
                receive_degree=int(((m>0).sum(1)!=positive.sum(1)).sum()),
                distribution=int(np.abs(np.sort(m.ravel())-np.sort(z.ravel())).sum()//2),
                concentration=float(np.sum(np.square(old.normalize(z)))),
                normalized=float(np.abs(old.normalize(z)-old.normalize(m)).sum()/(2*len(m))))
    return z,info


def examine(pair,seed,arm):
    out=[]
    stats=[]
    for d,m in enumerate(pair):
        z,info=disturb(m,seed,d,arm)
        out.append(old.normalize(z).astype(np.float32))
        stats.append(info)
    return out,stats


def fixture():
    a=np.random.default_rng(871051)
    data=tuple(a.choice([0,0,0,1,2,4,5,8],size=s).astype(np.int64)for s in ((10,7),(7,10)))
    ref=tuple(m.copy()for m in data)
    for i in range(1,4):
        for k in ARMS:
            (p,q),stats=examine(data,i,k)
            assert stats==examine(data,i,k)[1]
            for r in stats:
                assert r["moved"]>0 and r["moves"]>0 and not r["incoming"]
                assert (r["off_support"]==0)==(k=="weights")
                if k!="inputs":assert not r["outgoing"]
            for x,y in zip(data,ref,strict=True):assert np.array_equal(x,y)
    print("FLYBALANCE synthetic wiring verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fixture()
    if len(sys.argv)==2:
        pair,_=old.load(Path(sys.argv[1]))
        for i in range(1,4):
            for k in ARMS:
                _,stats=examine(pair,i,k)
                print(i,k,[(round(h["off_support"]/h["n"],4),round(h["lost"],4),
                      h["edges"]-h["overlap"],h["outgoing"])for h in stats])
