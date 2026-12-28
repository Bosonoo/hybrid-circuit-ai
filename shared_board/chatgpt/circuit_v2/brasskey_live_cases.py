"""BRASSKEYLIVE. Cohorts are identical across the five arms."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paperclip_cases import tasks,PANELS,syllabus,pin

ARMS=("full","forward","linked","joint","posts")
WIDTH=12


def batches(i):
    for p in PANELS:
        t=tasks(i,p)
        lengths=tuple(len(x["turns"])for x in t)
        for m in sorted(set(lengths)):
            idx=[j for j,f in enumerate(lengths)if f==m]
            for n in range(0,len(idx),WIDTH):
                base=idx[n:n+WIDTH]
                slots=(base*WIDTH)[:WIDTH]
                assert len(slots)==WIDTH
                yield p,tuple(slots),len(base),m


def seal(i):
    batches0=list(batches(i))
    total=sum(k for p,ids,k,m in batches0)
    unique={(p,j)for p,ids,k,m in batches0 for j in ids[:k]}
    assert len(unique)==total==144
    assert sum(m*k for p,ids,k,m in batches0)==672
    return pin(batches0)
