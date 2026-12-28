"""HASP. Matched opposed decisions on the same stream up to the command."""
from pathlib import Path
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicket_cases import course,pin,FIRST,c,exam

MODES=("base","unpaired","paired")
ARMS=tuple(f"{kind}_{mode}"for kind in ("sum","bind")for mode in MODES)
SPECIAL=1536
B=32
EPOCH=180


@lru_cache(None)
def groups(i):
    old=course(i,"weave")
    practice=list(range(FIRST))
    pairs=[]
    quiet=[]
    k=FIRST
    while k<len(old):
        a,b=old[k:k+2]
        if a[1]:
            assert a[1:]==b[1:][::-1]
            for x in (a,b):
                assert x[0].count(x[1])==x[0].count(x[2])==1
            assert a[0].index(a[1])<a[0].index(a[2]) and b[0].index(b[1])>b[0].index(b[2])
            assert a[0].split(". ")[:-2]==b[0].split(". ")[:-2]
            pairs.append((k,k+1))
        else:
            assert not any(a[1:]+b[1:])
            quiet.append((k,k+1))
        k+=2
    assert len(pairs)==SPECIAL//2 and len(quiet)==64
    return pairs,quiet,practice


def batches(i):
    pairs,quiet,practice=groups(i)
    r=random.Random(2827791+79*i)
    for _ in range(8):
        p=r.sample(pairs,len(pairs))
        q=r.sample(quiet,len(quiet))
        rest=r.sample(practice,len(practice))
        chunks=[4]*132+[5]*48
        r.shuffle(chunks)
        spare=[1]*64+[0]*116
        r.shuffle(spare)
        epoch=[]
        for n,x in zip(chunks,spare,strict=True):
            z=[v for row in p[:n]+q[:x]for v in row]
            a=B-len(z)
            data=z+rest[:a]
            p,q,rest=p[n:],q[x:],rest[a:]
            epoch.extend(data)
            yield data
        assert not p and not q and not rest and sorted(epoch)==list(range(B*EPOCH))


def audit():
    held={t[2]for t in exam()}
    for i in (1,2,3):
        old=course(i,"weave")
        order=list(batches(i))
        assert len(order)==1440
        assert all(len(b)==B for b in order)
        assert not any(q[0]in held for q in old)
        assert order==list(batches(i))
        print("HASP course",i,pin(old),pin(order))


if __name__=="__main__":audit()
