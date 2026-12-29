"""PENDULUM. Same words, two competing instructions, either one can be live."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import product
import random,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import handover_cases as old
from handover_cases import WORD,PAIR,label,position,pin,trace

EXAMS=("repeat","recombine","reword","extend")
TIMES=("standard","quick","slow","variable","pause")
PAST=("Before I said","I used to say","My old request was","I previously said",
      "I once chose","My earlier message was","I formerly asked","My past choice was")
LIVE=("Now I say","Today I say","My current request is","At present I say",
      "I now choose","My present message is","This time I ask","My current choice is")
OTHER=("In the past I said","That old plan was","Back then I said","What I used to ask was",
       "What I requested before was","My outdated instruction was","Until now I said","Previously my choice was")
ACTIVE=("My decision now is","My new plan is","At this moment I say","What I ask now is",
        "What I choose today is","My updated instruction is","From now on I say","Currently my choice is")
YES=("Go ahead","Answer me","Respond please","Do it","Send the reply","Proceed","Give an answer","Start now")
NO=("Do not answer","Say nothing","Stay quiet","Remain silent","Keep quiet","Cancel both","Stop","No reply")
NEWYES=("You may respond","Please begin","Answer now","Send it","Please do it","Start work","Yes go on","Reply please")
NEWNO=("Withhold your answer","Hold off","Never mind","Keep silent","Disregard that","Let it wait","No response","Do nothing")


def paired(base,y,addr,which,panel,ok,nope):
    assert 0<=which<8 and y in (0,2,3)
    current=(which+3)%8 if panel!="repeat"else which
    previous=(PAST if panel in EXAMS[:2]else OTHER)[which]
    live=(LIVE if panel in EXAMS[:2]else ACTIVE)[current]
    pairs=(NEWYES,NEWNO)if panel=="extend"else(YES,NO)
    yes,no=pairs[0][ok],pairs[1][nope]
    more=[]
    for reverse,withdraw in product((0,1),repeat=2):
        first,last=(yes,no)if withdraw else(no,yes)
        clauses=(f'{previous} "{first}".',f'{live} "{last}".')
        l,r=clauses[::-1]if reverse else clauses
        line=" ".join((base,l,r))
        assert len(line)<=256 and 0<len(WORD.findall(line))<=52,(len(line),line)
        if y>=2:
            for goal in (2,3):assert label(line,goal)==label(base,goal)
        # Index of the first contact in the visually second statement. For the pause test only.
        anchor=len(WORD.findall(base+" "+l))
        more.append((line,1 if withdraw else y,-1 if withdraw else addr,anchor))
    assert all(Counter(t.split())==Counter(more[0][0].split())for t,*_ in more)
    return tuple(more)


def base(noun,pick,reverse,direction,story):
    args=(old.OPEN[pick%4],old.REQUEST[pick%4],old.ROUTE[pick%4],old.CHOOSE[pick%5],
          old.CANCEL[0],PAIR[pick%len(PAIR)],noun,"")
    return old.build(args,reverse,direction,int(not story),0)


@lru_cache(maxsize=3)
def training(i):
    rng=random.Random(3012401+197*i)
    spread=[(m,n)for m in range(8)for n in range(128)]
    rng.shuffle(spread)
    units=[]
    for k,examples in enumerate(old.learning(i)[0]):
        group=[]
        for j,(_,noun,_,_)in enumerate(examples):
            which,offset=spread[8*k+j]
            d=2+(k+j//2)%2
            t,y,w=base(noun,rng.randrange(60),rng.randrange(2),d,(k+j)%2)
            group.extend((s,role,a)for s,role,a,_ in paired(t,y,w,which,"repeat",offset%8,(offset//8)%8))
        assert len(group)==32 and Counter(r[1]for r in group)=={0:8,1:16,2:4,3:4}
        units.append(tuple(group))
    assert len(units)==128
    assert all(v==2 for v in Counter((k,z%8,(z//8)%8)for k,z in spread).values())
    return tuple(units)


@lru_cache(maxsize=288)
def block(i,j,panel):
    assert 0<=j<24 and panel in EXAMS
    noun=trace.key(i)[2*j]["words"][0]
    collection=[]
    for k,(direction,story)in enumerate(product((2,3),(0,1))):
        t,y,w=base(noun,j,(j+j//8)%2,direction,story)
        collection.extend(paired(t,y,w,j%8,panel,(3*j+j//8+2)%8,(5*j+2*(j//8)+1)%8))
    assert len(collection)==16 and len(set(x[0]for x in collection))==16
    # Keep marks, but count them independently of the adjacent lexical token.
    def tokens(t):return Counter(re.findall(r"[A-Za-z]+|[^A-Za-z\s]",t))
    assert all(tokens(t)==tokens(collection[0][0])for t,*_ in collection)
    return tuple(collection)


def delays(n,anchor,clock):
    # No goal, word identity, disposition or saved answer is used.
    assert 0<=anchor<n and clock in TIMES
    if clock=="quick":return (.5,)*n
    if clock=="slow":return (2.,)*n
    if clock=="variable":return tuple((1.5,.5,1.25,.75)[k%4]for k in range(n))
    if clock=="pause":return tuple(8. if k==anchor else 1. for k in range(n))
    return (1.,)*n


@lru_cache(maxsize=3)
def audit(i):
    oldset=old.audit(i)
    course=training(i)
    phrases={s for group in course for s,_,_ in group}
    panels=[block(i,j,p)for p in EXAMS for j in range(24)]
    alltests=[s for group in panels for s,*_ in group]
    assert len(set(alltests))==len(alltests)==1536
    assert not phrases.intersection(alltests)
    original={s for group in old.practice(i)for s,_,_ in group}
    assert not original.intersection(alltests)and not original.intersection(phrases)
    assert set(PAST+LIVE).isdisjoint(OTHER+ACTIVE)
    assert set(YES+NO).isdisjoint(NEWYES+NEWNO)
    for j in range(24):
        for p in EXAMS:
            group=block(i,j,p)
            for q in range(0,16,4):
                assert group[q][0]!=group[q+1][0] and group[q][1]==group[q+2][1]!=1
                assert group[q+1][1]==group[q+3][1]==1
    return dict(seed=i,previous=pin(oldset),curriculum=pin(course),distinct=len(phrases),
                contacts=sum(len(WORD.findall(t))for g in course for t,*_ in g),
                held=pin(panels),timing=pin([delays(36,26,m)for m in TIMES]))


if __name__=="__main__":
    for i in (1,2,3):print("PENDULUM",i,pin(audit(i)),audit(i)["distinct"],audit(i)["contacts"])
