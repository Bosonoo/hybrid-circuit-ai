"""SECONDPOST. Counterbalanced histories for learning delayed relationship use."""
from collections import Counter
from itertools import product
import random
import incharacter_cases as c
from incharacter_lesson import pair_source
import interlude_cases as e

SEED=1574041
ARMS=("delayed","bag","label","gru")
TESTS=ARMS+("temporary","hold","examiner","erase","exchange")
PANEL=("familiar","editor","facts","both","no_gap","long_gap")
KIND=("job","tool","effect")
BATCH=32
EPOCHS=12
LR=.008
N=2880
STEPS=N*EPOCHS//BATCH
SIGN=c.signature
GAPS=("How are you today?","Say hello.","What is one plus one?","How many days are in a week?",
      "Good morning.","What is your name?","What comes after Tuesday?","Do you like stories?")
EXTRA=("Hello there.","Are you ready to move on?","What comes after Monday?","What is two plus three?",
       "Thank you for waiting.","Could you tell me the day?","How is your morning?","Say good night.")
assert not set(GAPS)&set(EXTRA)


def case(tag,j,d,change,role,p,before,other,questions,delay,fresh):
    second=e.say(role,p,other["setup"],fresh)
    gold=tuple(before[k]for k in KIND)
    new=tuple(other[k]for k in KIND)
    assert (gold[0]!=new[0])and((gold[1]!=new[1])==(change==1))
    assert (gold[1]==new[1])==(gold[2]==new[2])
    return dict(panel=tag,group=j,world=d,change=change,role=role,p=p,
         messages=(before["setup"],second,*delay),questions=tuple(questions),
         initial=gold,revised=new,target=gold if role else new)


def course(i):
    assert i in (1,2,3)
    g=random.Random(SEED+i)
    pairs=[]
    while len(pairs)<120:
        k=pair_source(g)
        if k not in pairs:pairs.append(k)
    assert not set(pairs)&set(c.held())
    rows=[]
    for j,(jobs,tools)in enumerate(pairs):
        for p in range(8):
            d=g.randrange(4)
            change=1+((j+p)%2)
            shape=g.choice(c.SETUP)
            describe=lambda k:c.descriptions(jobs,tools,*c.DIRECTIONS[k],shape)
            a,b=describe(d),describe(d^change)
            q=g.choice(c.REQUEST)[1:]
            delay=(g.choice(GAPS),)
            rows.extend(case("lesson",j,d,change,r,p,a,b,q,delay,False)for r in range(3))
    assert len(rows)==N
    return rows


def deck():
    out=[]
    for panel in PANEL:
        style="common"if panel in ("familiar","editor")else "novel"
        fresh=panel not in ("familiar","facts")
        n={"long_gap":8,"no_gap":0}.get(panel,1)
        for j,d in product(range(24),range(4)):
            change=1+(j+d//2)%2
            a=c.trial(style,j,*c.DIRECTIONS[d])
            b=c.trial(style,j,*c.DIRECTIONS[d^change])
            p=(j+3*d)%(4 if fresh else 8)
            delay=tuple(EXTRA[(j+d+s)%8]for s in range(n))
            out.extend(case(panel,j,d,change,r,p,a,b,a["ask"][1:],delay,fresh)for r in range(3))
    assert Counter(z["panel"]for z in out)==dict.fromkeys(PANEL,288)
    assert all(len(a["questions"])==3 for a in out)
    for r in range(3):
        for z in out[r::3]:assert z["role"]==r
    return out


def orders(i):
    g=random.Random(SEED+i+1024)
    x=list(range(N))
    for _ in range(EPOCHS):
        g.shuffle(x)
        for j in range(0,N,BATCH):yield x[j:j+BATCH]


def audit(i):
    train=course(i)
    rows=deck()
    assert len(train)==N and len(rows)==1728
    assert not {x["messages"][0]for x in train}&{x["messages"][0]for x in rows}
    assert not {x["messages"][1]for x in train}&{x["messages"][1]for x in rows}
    assert len({(z["messages"],z["questions"])for z in rows})==len(rows)
    for panel in PANEL:
        group=[r for r in rows if r["panel"]==panel]
        for j in range(0,len(group),3):
            a,b,cold=group[j:j+3]
            for k in ("initial","revised","questions","change"):
                assert a[k]==b[k]==cold[k]
            assert a["messages"][2:]==b["messages"][2:]==cold["messages"][2:]
        assert sum(z["change"]==1 for z in group)==144
    return train,rows
