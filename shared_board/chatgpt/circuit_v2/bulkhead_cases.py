"""BULKHEAD. Two existing practice sources. No test cases enter the fitted labels."""
from pathlib import Path
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import viaductr_cases as learn
import placard_cases as turns
from viaductr_cases import pin,STEPS
from farshore_cases import block
from cargo_cases import plan,deck,SCENES
ARMS=("words","contact","scramble")
PRIOR=("current","only","joint","ratio")
MODES=(*PRIOR,*ARMS)


@lru_cache(maxsize=3)
def schedule(i):
    assert i in (1,2,3)and learn.K==16 and STEPS==384
    data=[]
    r=random.Random(9152463+1973*i)
    for j in range(1,STEPS+1):
        batch=turns.sample(i,j)["range"]
        switches=[v[0]for v in batch if v[1]]
        old=[v[0]for v in batch if not v[1]]
        assert len(switches)==12 and len(old)==10
        sample=switches+[old[((j-1)*4+k)%len(old)]for k in range(4)]
        new=[v[0]for v in learn.practice(i,j)]
        assert len(sample)==len(new)==16
        labels=[0]*16+[1]*16
        shuffled=labels.copy()
        r.shuffle(shuffled)
        data.append((new+sample,labels,shuffled))
    return data


def check():
    test={q for p in ("distant","remote","tide")for d in (4,6)for v in block(p,d)for q in v[0]}
    events={q for p in SCENES for t in deck()[48:]for q in (*plan(t,p)[0],t[7])}
    for i in (1,2,3):
        data=schedule(i)
        fresh={q for examples,_,_ in data for q in examples[:16]}
        earlier={q for examples,_,_ in data for q in examples[16:]}
        assert not fresh&(test|earlier|events)
        print(i,pin(data),len(fresh),len(earlier),len(earlier&events),flush=True)


if __name__=="__main__":check()
