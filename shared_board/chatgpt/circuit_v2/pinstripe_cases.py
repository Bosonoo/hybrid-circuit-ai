"""PINSTRIPE. Equal words, relationships and lecture length. Only the order of words varies."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from functools import lru_cache
from collections import Counter
import lengthwise_cases as previous
from lengthwise_cases import STEPS,K,pin,SETS,PANELS,WAYS,EXPECTED,pieces,guest,alternate,setup,deck
FIT=("blend",)
ARMS=("original_vary","close_vary","across_vary","blend","blend_vary")


@lru_cache(None)
def practice(i,j):
    near,far=previous.practice(i,j)
    fresh=[k for k,(a,b)in enumerate(zip(near,far,strict=True))if a!=b]
    assert len(fresh)==8
    advance=set(random.Random(4881449+i*571311+j*31).sample(fresh,4))
    batch=tuple(far[k]if k in advance else a for k,a in enumerate(near))
    assert sum(a!=b for a,b in zip(batch,near))==sum(a!=b for a,b in zip(batch,far))==4
    assert all(a[1:]==b[1:]==z[1:]and Counter(pieces(a[0]))==Counter(pieces(b[0]))==Counter(pieces(z[0]))
                  for a,b,z in zip(near,far,batch,strict=True))
    return (batch,)


def exposure(i):
    total=[]
    for j in range(1,STEPS+1):
        b,=practice(i,j)
        n=[len(pieces(u))for u,_,_ in b]
        total.append((sum(n),K*max(n)))
    return tuple(map(sum,zip(*total)))


def digest():return previous.digest()


if __name__=="__main__":
    for i in (1,2,3):
        print(i,exposure(i),pin([practice(i,j)[0]for j in range(1,STEPS+1)]))
