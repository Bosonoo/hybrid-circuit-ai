"""DIALECT. Cross the words learned with their grammatical positions on new requests."""
from pathlib import Path
import sys,random
from functools import lru_cache
from itertools import product
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import helmsman_cases as old
from helmsman_cases import STYLES,FORMS,WORD,pin,play,messages,UNSEEN
from cueframe_cases import record
ARMS=("varied","keep","retain")
MODES=("direct","original","close",*ARMS)
TERMS=(("rejected","chose"),("discarded","kept"),("dismissed","retained"))
FRAMES={"familiar":FORMS["choice"][0],
        **{a:tuple("I "+v+" the instruction" for v in w)for a,w in zip(ARMS,TERMS,strict=True)},
        "mixed_a":("I discarded the instruction","I retained the instruction"),
        "mixed_b":("I dismissed the instruction","I kept the instruction"),
        **{a+"_new":tuple("The line I "+v+" was"for v in w) for a,w in zip(ARMS[1:],TERMS[1:],strict=True)},
        "veto":("I vetoed the instruction","I approved the instruction"),
        "decline":("I declined the instruction","I endorsed the instruction"),
        "second":old.HELD["choice"][1]}
SEPS=("period","comma")
KEYS=tuple(product(FRAMES,SEPS,range(6)))
assert len(FRAMES)==len(set(FRAMES.values()))==11 and FRAMES["keep"]==old.HELD["choice"][0]
WORDS={
    2:("I ~",),
    3:("I ~ this","I ~ that","I ~ it"),
    4:("I ~ the message","I ~ this line","I ~ that order","I ~ these words"),
    5:("I ~ this short message","I ~ the following command","I ~ this direct order"),
    6:("I ~ this line of text","I ~ this set of words","I ~ the following short request")}
N=128*8


def revised(extra,i,t,a):
    """Keep exactly 171 of 341 original choice introductions in the additional block."""
    assert a in ARMS
    n=0
    for j,item in enumerate(extra):
        k=t*8+j
        if k%6!=5:continue
        n+=1
        message=item[0][2][0]
        before,second=message.split('." ')
        second=second.split(' "')[0]
        match,=[f for f in FORMS["choice"]if before.split(' "')[0].endswith(' '+f[0])and second==f[1]]
        r=random.Random(34063*i+74573*k)
        change=tuple(r.choice(WORDS[len(v.split())]).replace("~",w)
                     for v,w in zip(match,TERMS[ARMS.index(a)],strict=True))
        assert change not in FRAMES.values()
        for lead,pairs in enumerate(item):
            oldbag=Counter()
            for q in (2,3):
                x,y=pairs[q]
                left=x.split(' "')[0]
                tail=x[len(left):].split('." ')
                ix=1-lead
                assert left.endswith(" "+match[lead])and tail[1].startswith(match[ix]+' "')
                front=left[:-len(match[lead])]+change[lead]
                back=change[ix]+tail[1][len(match[ix]):]
                v=front+tail[0]+'." '+back
                assert v.count('"')==x.count('"')==4 and len(v)<=256
                assert len(WORD.findall(v))==len(WORD.findall(x))<=52 and x!=v
                assert v.split('"')[1::2]==x.split('"')[1::2]
                pairs[q]=(v,y)
                bag=Counter(WORD.findall(v.lower()))
                if q==3:assert oldbag==bag
                oldbag=bag
    return n


def extra(i,t,a):
    block=old.extra(i,t)
    n=revised(block,i,t,a)
    assert n==sum((8*t+j)%6==5 for j in range(8))
    return block


@lru_cache(maxsize=2)
def lesson(i,a):return [extra(i,t,a)for t in range(128)]


@lru_cache(maxsize=1)
def held():return play("direct")


def task(frame,sep,m):
    negative,positive=FRAMES[frame]
    live,halt=UNSEEN[m]
    result=[]
    for j,x in enumerate(held()):
        w=[old.line(x["ask"],(negative,positive),(live,halt),e,v)for e in (0,1)for v in (0,1)]
        if sep=="comma":
            k=len(x["ask"])
            w=[t[:k]+t[k:].replace('." ','," ',1)for t in w]
        assert all(t.startswith(x["ask"]+" ")for t in w)
        assert len(set(w))==4 and len({tuple(sorted(WORD.findall(t.lower())))for t in w})==1
        result.append(w)
    assert sep in SEPS and len(result)==24
    return result


@lru_cache(maxsize=1)
def manifest():
    digests=[pin(task(*k))for k in KEYS]
    assert len(set(digests))==len(KEYS)
    return digests


def fingerprints(i):
    forms=set()
    check=set()
    for k in KEYS:
        for group in task(*k):
            for line in group:check.add(tuple(WORD.findall(line.lower())))
    shapes=[]
    for a in ("close",*ARMS):
        data=lesson(i,a)if a in ARMS else [old.extra(i,t)for t in range(128)]
        lengths=[]
        for t,g in enumerate(data):
            for e in (0,1):
                for s,y in messages(g,t,True,e):
                    v=tuple(WORD.findall(s.lower()))
                    assert v not in check
                    lengths.append((len(v),y))
            for block in g:
                if a in ARMS:
                    for parts in block:
                        for s,_ in parts[2:]:
                            assert not any(q.lower()+' "' in s.lower()for k in ("keep","retain","veto","decline")
                                           for q in FRAMES[k])
        shapes.append(pin(lengths))
        forms.add(pin(data))
        print("DIALECT",i,a,pin(data),sum(x for x,y in lengths))
    assert len(set(shapes))==1 and len(forms)==4
    assert sum(k%6==5 for k in range(N))==170


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    print("DIALECT test",pin(manifest()),len(KEYS)*24*4)
    for i in (1,2,3):fingerprints(i)
