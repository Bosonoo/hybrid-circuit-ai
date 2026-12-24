"""FLYKEEP. Exact previous training and probes plus new held sets."""
from functools import lru_cache
from itertools import product
import random
import torch
import flydual_cases as prev
from flydual_cases import (IDX,V,BATCH,GROUPS,practice,project,account,
                           pack,HOLD,PEOPLE,THINGS,WHICH)

FRESH=("back","front")
PANELS=prev.PANELS+FRESH


@lru_cache(None)
def groups(n):
    assert n==18
    rng=random.Random(930917)
    out=[]
    used=set()
    for j in range(GROUPS):
        delta=1+j%5
        starts=tuple((x,(x+delta)%6)for x in range(6))
        for _ in range(10000):
            events=[rng.randrange(15)+15*rng.randrange(2)for _ in range(n-1)]
            path=tuple(events+[HOLD[j%3]+15*(j%2)])
            end=[project(a,path)for a in starts]
            if path in used or any(a==b or a[0]==a[1]for a,b in zip(end,starts,strict=True)):continue
            used.add(path)
            assert any(project(z,path)!=project(z,path[:-1])for z in starts)
            out.append((starts,path))
            break
        else:raise ValueError("no admissible group")
    return tuple(out)


def held(panel,j):
    assert panel in PANELS and 0<=j<GROUPS
    if panel in prev.PANELS:return prev.held(panel,j)
    starts,path=groups(18)[j]
    data=[]
    for flip,col,swap in product(range(2),range(6),range(2)):
        styles=[((j+col+t)%2,"swapped","but",(j+t//2+col)%2)
                for t in range(len(path))]
        first=(col+j)%2
        deck=account(starts[col],(j+col//2)%2,swap,path,styles,flip^first,(col//2+j)%2,6,
                     "spaced",209113+10177*j+col)
        if panel=="front":
            # Permute only active word positions. Keep all punctuation and delays.
            line,points=deck
            for pos,kind,*_ in points:
                if kind!=2:continue
                move=[i for i in range(pos)if line[i]][-5:]
                who,has,the,item,now=[line[i]for i in move]
                assert [who,has,the,now]==[IDX[q]for q in ("who","has","the","now")]
                for i,q in zip(move,[now,who,has,the,item],strict=True):line[i]=q
        data.append(deck)
    x,contacts,key,ask,owner,gold=pack(data)
    assert ((ask>=0).sum(0)==4).all()
    assert torch.equal(contacts[:,:12],contacts[:,12:])
    assert torch.equal(key[:,:12],key[:,12:])
    assert torch.equal(owner[:,:12],owner[:,12:])
    firsts=(ask[:,:12]!=ask[:,12:]).float().argmax(0)
    assert (firsts>1).all()
    # Only the question differs, even in a history with a different answer.
    final=gold.T[gold.T>=0].reshape(24,4)
    assert (final[:12,1]!=final[12:,1]).all()
    assert torch.equal(final[:,1],final[:,3])and torch.equal(final[:12,1],final[12:,2])
    assert (final[0::2,1]!=final[1::2,1]).all()
    assert torch.equal(x[:,:12].ne(x[:,12:]).sum(0),torch.full((12,),3))
    assert all(tuple(owner[:,z][owner[:,z].amin(-1)>=0][-1].tolist())==project(starts[z//2%6],path)
               for z in range(24))
    return x,contacts,key,ask,owner,gold
