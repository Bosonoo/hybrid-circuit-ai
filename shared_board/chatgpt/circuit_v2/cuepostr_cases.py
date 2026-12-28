"""CUEPOSTR. Match the lesson words exactly while changing which cue points at which action."""
from pathlib import Path
import sys,random,re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepost_cases as base
from cuepost_cases import c,extra,old,earlier,deck,POINT,WRITE,pin
from foundry_cases import STEPS,NEG,SEEN,EVENTS,form,choose

CUES=(("Follow this.","Ignore this."),("Do this.","Skip this."),
      ("Use this one.","Disregard this one."),("My request.","My rejected idea."),
      ("Please do this.","Please ignore this."),("This is wanted.","This is cancelled."))
HELD=(("Do this.","Ignore this."),("Follow this.","Skip this."),("Please do this.","Disregard this one."))
CATEGORIES=((2,0),(2,0),(1,0),(1,2))
VARIANTS=("last","paired")


def line(context,labels,cue,first):
    x,y=range(2)if first else (1,0)
    return " ".join((context,cue[x],labels[0],cue[y],labels[1]))


def pair(context,labels,roles,cue,first,variant):
    a,b=roles
    one=line(context,labels,cue,first)
    two=line(context,labels,cue,not first)
    if variant=="paired":return ((one,a if first else b),(two,b if first else a))
    assert variant=="last"
    return ((line(context,labels[::-1]if first else labels,cue,False),a if first else b),
            (line(context,labels if first else labels[::-1],cue,False),b if first else a))


def course(i,j):
    r=random.Random(282747+i*51221+319*j)
    same=base.course(i,j)
    packets={k:list(same)for k in VARIANTS}
    for a,b in r.sample(CATEGORIES,4):
        tools=r.choice(SEEN)
        need=EVENTS[r.choice(tools)].request[r.randrange(2)]
        view=form(tools,r.randrange(2),r.randrange(2),choose(r,False))
        context=view.partition(". ")[2]+" "+need.capitalize()+"."
        phrases=(r.choice(WRITE),r.choice(NEG).strip(),r.choice(POINT))
        labels=(phrases[a],phrases[b])
        cue=r.choice(CUES)
        first=r.choice((True,False))
        for kind in VARIANTS:packets[kind].extend(pair(context,labels,(a,b),cue,first,kind))
    return packets


def lessons(i):
    data={k:[] for k in VARIANTS}
    held={s for p,n,s,y,m in evaluation()}
    def bag(s):return Counter(re.findall("[A-Za-z]+|[.,!?]",s))
    for j in range(1,STEPS+1):
        d=course(i,j)
        for n,((s,y),(t,z))in enumerate(zip(d["last"],d["paired"],strict=True)):
            assert y==z and bag(s)==bag(t)
            if n<14:assert s==t
            else:
                assert s not in held and t not in held
                assert max(len(re.findall("[A-Za-z]+",x))for x in (s,t))<=52
        for k in VARIANTS:data[k].extend(d[k])
    for k in data:assert Counter(y for s,y in data[k])=={-1:6400,0:3200,1:1600,2:2880}
    return data


def controlled(z,j,novel,test):
    q=z[-1]["ask"][0]
    last,=[t for t in POINT if q.endswith(" "+t)]
    q=q[:-len(last)].rstrip()
    n=j//4
    ends=(WRITE[n%3],NEG[(2*n+1)%3].strip(),POINT[(n+1)%3])
    a,b=((2,0),(1,0),(1,2))[test]
    cue=HELD[n%len(HELD)]if novel else CUES[n%len(CUES)]
    for idx,ab in enumerate(((a,b),(b,a))):
        for first in (True,False):
            t=line(q,[ends[x]for x in ab],cue,first)
            yield idx*2+int(not first),t,ab[0 if first else 1]


def evaluation():
    yield from base.packets()
    for j,z in enumerate(deck()[48:]):
        for novel in (0,1):
            for test in range(3):
                for code,t,y in controlled(z,j,novel,test):
                    yield f"cross{novel}{test}{code}",j,t,y,-1


def evaluate(lex):
    return [*evaluation(),*(("threader",n,s,v,p)for n,(s,v,p)in enumerate(old.probe(lex)))]


def audit():
    result=list(evaluation())
    assert len(result)==2376==len({(p,n)for p,n,*_ in result})
    assert max(len(re.findall("[A-Za-z]+",s))for p,n,s,_,_ in result)<=52
    for k in range(1224,len(result),4):
        quads=result[k:k+4]
        assert len({t for _,_,t,_,_ in quads})==4 and list(sorted(Counter(y for _,_,_,y,_ in quads).values()))==[2,2]
        bags=[Counter(re.findall("[a-z]+",t.lower()))for _,_,t,_,_ in quads]
        assert all(b==bags[0]for b in bags)
    return pin(result)


if __name__=="__main__":
    print(audit())
    for i in (1,2,3):
        v=lessons(i)
        print(i,[pin(v[k]) for k in VARIANTS])
