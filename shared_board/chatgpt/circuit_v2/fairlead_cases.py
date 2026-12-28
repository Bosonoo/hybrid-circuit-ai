"""FAIRLEAD. One conversation, two tasks, same bags of words in opposite requests."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farshore_cases as held
import headland_cases as practice
from headland_cases import pin,w,PAIR,label
from cargo_cases import deck
from archway_cases import WORD,position

ARMS=("still","across")
PANEL=("distant","remote","tide")
SHAPE=tuple((p,d)for p in PANEL for d in (4,6))
ORDERS=("alone","before","after")  # switch account placed before or after the route
STEPS=1024
N=48
TERMS=set(word for pair in PAIR for word in pair)


def rotate(line,item):
    chunks=re.split(r"(?<=[.?]) ",line)
    assert len(chunks)==3 and " ".join(chunks)==line
    a,b=[j for j,x in enumerate(chunks)if TERMS.intersection(WORD.findall(x.lower()))]
    assert item in WORD.findall(chunks[3-a-b])
    chunks[a],chunks[b]=chunks[b],chunks[a]
    other=" ".join(chunks)
    assert other!=line and Counter(line.split())==Counter(other.split())
    return other


def cross(packet,k):
    opposite=[]
    for j,row in enumerate(packet):
        if (j+k)%4<2:
            opposite.append(row)
            continue
        facts,item,depth,probes=row
        prompts=[]
        for text,y,idx in probes[:2]:
            change=rotate(text,item)
            assert label(change,y)>=0
            prompts.append((change,y,position(change,item)))
        stop=probes[2][0]
        if stop not in facts:
            who,=[n for n,(s,_,_)in enumerate(probes[:2])if stop.startswith(s+" ")]
            stop=prompts[who][0]+stop[len(probes[who][0]):]
        prompts.extend(((stop,1,-1),probes[3]))
        for a,b in zip(probes,prompts,strict=True):
            assert Counter(a[0].split())==Counter(b[0].split())and a[1]==b[1]
        opposite.append((facts,item,depth,tuple(prompts)))
    return opposite


def learning(i):
    old,annotations=practice.course(i)
    alternate=[cross(v,t)for t,v in enumerate(old)]
    assert len(old)==w.COUNT==128 and all(len(p)==8 for p in old)
    assert all(sum(a!=b for a,b in zip(x,y,strict=True))==4 for x,y in zip(old,alternate,strict=True))
    return old,annotations,alternate


def names(seq):
    return {k.lower()for item in seq for k in WORD.findall(item)}


@lru_cache(maxsize=6)
def tables(p,d):
    assert (p,d)in SHAPE
    route=held.block(p,d)[:N]
    supply=deck()[48:]
    assert len(route)==len(supply)==N
    # Match all 12 four-way sets bijectively. Do not place a switch object
    # inside a route with the same label. Match entirely before evaluation.
    def pathkeys(j):
        return names([text for k in range(j,j+4)for text in (*route[k][0],route[k][4])])
    def used(t):
        return {v.lower()for line in t[6]for v in line}
    starts=range(0,N,4)
    options={j:[k for k in starts if not pathkeys(j)&used(supply[k])]for j in starts}
    matching={}
    def add(j,seen):
        for k in options[j]:
            if k in seen:continue
            seen.add(k)
            if k not in matching or add(matching[k],seen):
                matching[k]=j
                return True
        return False
    for j in starts:assert add(j,set())
    order={j:k for k,j in matching.items()}
    visits=[]
    for j,row in enumerate(route):
        k=order[4*(j//4)]+j%4
        t=supply[k]
        seq,q,path,withdraw,unknown,earlier=row
        demo,ask=t[-1]["split"]
        assert len(q)==4 and len(path)==d+1 and len(set(q))==4
        assert not used(t)&pathkeys(4*(j//4))
        assert all(Counter(WORD.findall(r.lower()))==Counter(WORD.findall(q[z^1].lower()))for z,r in enumerate(q))
        assert q==route[j^2][1]and path[1]!=path[-1]and path[-1]!=route[j^2][2][-1]
        assert all(1<=len(WORD.findall(x))<=52 for x in (*seq,t[5],demo,ask,t[7],*q,withdraw,unknown,earlier))
        visits.append((k+48,(t[5],demo),ask,t[7],seq,q,withdraw,unknown,earlier,path,t[6]))
    assert sorted(v[0]for v in visits)==list(range(48,96))
    for j,x in enumerate(visits):
        y=visits[j^2]
        assert x[2]==y[2]and x[10]==y[10][::-1]and x[5]==y[5]
    return tuple(visits)


def prefix(row,order):
    assert order in ORDERS
    first,second=row[1],row[4]
    if order=="alone":return second
    return (*first,*second)if order=="before"else (*second,*first)


def seal():
    return pin([SHAPE,ORDERS,[tables(*t)for t in SHAPE]])


def check():
    print(seal())
    prompts={v.replace(row[9][0],"~")for t in SHAPE for row in tables(*t)for v in row[5]}
    for i in (1,2,3):
        old,aux,alt=learning(i)
        for packet in (*old,*alt):
            for _,name,_,task in packet:
                for q,_,_ in task[:2]:
                    assert q.replace(name,"~")not in prompts
        print(i,pin(old),pin(aux),pin(alt),sum(u!=v for x,y in zip(old,alt,strict=True)
            for a,b in zip(x,y,strict=True)for u,v in zip(a[3],b[3],strict=True)))


if __name__=="__main__":check()
