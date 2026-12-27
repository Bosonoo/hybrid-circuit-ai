"""GUESTPASS. Teaching twins with equal later requests, one changed assignment."""
import sys,random
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import vouch_cases as v
from vouch_cases import pin,SETS,ALL
import byname_cases as b
from byname_cases import c,TRAIN
STEPS=256
BATCH=32
RATE=.01
ARMS=("now","carry")
PROBES=("off","fixed","now","cut","carry")
RETURN=("Who has the ~ now?","Where did the ~ go?","Who has my ~?")
CHATS=tuple(x for x,_ in c.CHATS)
TWINS=(("meaning","replaced"),("reassigned","unknown"))
ABSENT=("unknown","replaced")


def practice(i,step):
    assert i in (1,2,3)and 1<=step<=STEPS
    r=random.Random(7844333+479*i+15427*step)
    histories=[]
    for n in range(BATCH//4):
        tools=r.sample(c.ITEMS,2)
        lesson,roles,_=r.choice(list(c.block(r,r.sample(c.PEOPLE,2),tools,r.sample(c.SITES,2),False,False,False)))
        aliases=r.sample(TRAIN,3)
        offset=r.randrange(2)
        words=[r.choice(b.FORMS)for _ in range(2)]
        quiet=r.choice(b.WAIT)
        def teach(choice):
            links=[(aliases[choice],tools[offset]),(aliases[2],tools[1-offset])]
            if n%2:links.reverse()
            return " ".join(b.phrase(a,t)for a,t in zip(words,links,strict=True))+quiet
        support=[teach(k)for k in range(2)]
        prompt=r.choice((b.OWNER[0],b.OWNER[1],"Who has my ~?"))
        follow=r.choice(b.PLACE)
        tale=r.choice(b.PLOT)
        restart=r.choice(RETURN).replace("~",tools[1-offset])if n<4 else (
                   r.choice(CHATS[:6])if n<6 else r.choice(b.END))
        for who in (0,1):
            for absent in (0,1):
                turns=[lesson[0][0],support[who^absent],prompt.replace("~",aliases[who]),follow,tale,restart]
                histories.append((turns,[0,0,absent,absent,absent,0]))
    return histories


@lru_cache(None)
def case(d,p,j):
    raw=v.case(d,p,j)
    n=raw["first"]
    known=raw["roles"][1][0]
    if p in v.MIRRORS:known=v.case(d,"meaning",j)["roles"][1][0]
    # Independent of changed teaching, switch to a real, explicitly identified item.
    assert known in c.ITEMS and known in raw["lines"][0].lower()
    switch=RETURN[j%len(RETURN)].replace("~",known)
    # Last three practice-chat forms have no exposure in the new fit.
    ordinary=CHATS[6+j%3]
    assert len(raw["lines"])==n+4
    return dict(first=n,lines=raw["lines"]+[switch,ordinary],key=pin(raw["lines"]),panel=p,absent=int(p in ABSENT))


@lru_cache(None)
def deck():
    return [case(d,p,j)for d in SETS for p in ALL for j in range(48)]


def check():
    v.c.check()
    assert len(deck())==1344
    for d in SETS:
        for j in range(48):
            for a,z in TWINS:
                x,y=(case(d,k,j)["lines"]for k in (a,z))
                assert x[:1]==y[:1]and x[1]!=y[1]and x[2:]==y[2:]
    print("GUESTPASS",pin(deck()))
    for i in (1,2,3):
        lessons=[practice(i,j)for j in range(1,1+STEPS)]
        assert all(len(h)==BATCH for h in lessons)
        for cohort in lessons:
            for x,y in zip(cohort[::2],cohort[1::2],strict=True):
                assert x[0][:1]==y[0][:1]and x[0][2:]==y[0][2:]and x[0][1]!=y[0][1]
                assert sum(x[1])==0 and sum(y[1])==3
                assert not set(x[0]+y[0])&set(CHATS[6:])
        print("GUESTPASS",i,pin(lessons))


if __name__=="__main__":check()
