"""SCRUTINEER. Freeze five independent wording contrasts, without touching received text."""
from pathlib import Path
from functools import lru_cache
import sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from handover_exam import cases as c,pin

FACTORS=("opening","story","path","choice","withdrawal")
WORDS=((c.OPEN,c.OTHER),(c.REQUEST,c.FRESH),(c.ROUTE,c.FAR),(c.CHOOSE,c.HELD),(c.CANCEL,c.PAUSE))
ARMS=("direct","repeat","paired","complete")
CROSS=tuple(itertools.product((0,1),(2,3),(0,1),(0,1)))


def parts(i,j,m):
    indices=(j,j//2+7*j,j//4+j,j//3,j//2)
    words=[p[(m>>b)&1]for b,p in enumerate(WORDS)]
    return (*(u[k%len(u)]for u,k in zip(words,indices,strict=True)),
            c.PAIR[j%len(c.PAIR)],c.trace.key(i)[2*j]["words"][0],"")


def ref(m,k):
    return m if k%2 else (m&15),k


@lru_cache(maxsize=72)
def block(i,j):
    assert i in (1,2,3)and j in range(24)
    table={}
    for m in range(32):
        part=parts(i,j,m)
        for k,key in enumerate(CROSS):
            q=c.build(part,*key)
            index=ref(m,k)
            if index==(m,k):table[index]=q
            assert table[index]==q
            if k>=2:assert c.bag(q)==c.bag(table[ref(m,k%2)])
            if k%2:assert q[0]==table[ref(m,k-1)][0]+part[4]
        if m in (0,31):
            assert tuple(table[ref(m,k)]for k in range(16))==c.block(i,j,c.PANELS[int(m>0)])
    assert len(table)==len(set(q[0]for q in table.values()))==384
    return tuple((m,k,*q)for (m,k),q in table.items())


@lru_cache(maxsize=3)
def audit(i):
    rows=[block(i,j)for j in range(24)]
    messages=[q[2]for b in rows for q in b]
    assert len(set(messages))==len(messages)==9216
    practise={q[0]for s in c.practice(i)for q in s}
    assert not practise.intersection(messages)
    return pin(rows)


if __name__=="__main__":
    for i in range(1,4):print(i,audit(i))
