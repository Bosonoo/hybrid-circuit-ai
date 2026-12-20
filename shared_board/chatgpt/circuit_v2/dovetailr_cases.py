"""Matched extra sentences. Position and variety change separately."""
from collections import Counter
from pathlib import Path
import random
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_train import signature
import dovetail_cases as base

SALT=7773941
COURSES=("before","between","broad","joint")
PANELS=(*base.EPISODES,*base.SINGLE,"twice")
HOLD=("The lamp has just gone out. Don't respond.",
      "I'm taking a break. No answer, please.",
      "It will rain soon. There is nothing to do.",
      "Just a thought. Leave both tools alone.",
      "A bus crossed the bridge. Please say nothing.",
      "The bird sat in the tree. No need for an answer.",
      "Let's pause here without writing any reply.",
      "A brown hat is on the shelf. Please leave it there.")
ASK=(("Who had the {x} to begin with?","Who now owns the {x}?","Who kept their own {y}?"),
     ("Who let the {x} go?","Who got hold of the {x}?","Who hung on to the {y}?"),
     ("Who gave away a {x}?","Who received a {x}?","Who held the {y} all along?"),
     ("Who was holding the {x} before?","Who ended with the {x}?","Whose {y} stayed in place?"),
     ("Which one handed the {x} over?","Who got a {x}?","Who still holds their {y}?"),
     ("Who gave a {x} to someone?","Who came away with a {x}?","Who had the same {y} throughout?"),
     ("Which person passed the {x}?","Who holds the {x} after that?","Who held the same {y}?"),
     ("Whose {x} was it at first?","Who has that {x} now?","Who kept that {y}?"))
CMD=(("Please type their name.","Please click that name."),
     ("Type it for me.","Point at that person."),
     ("Spell their name.","Click on the answer."),
     ("Type in the name.","Point out their name."),
     ("Just type the answer.","Please point at it."),
     ("Please spell this name.","Click on one name."),
     ("Type it here.","Point to the person."),
     ("Type that name.","Please point to that person."))

LATER=("The cat just yawned. No reply is needed.",
       "I can hear music in the hall. Don't do anything.",
       "A clock sits over the sink. Leave it alone.",
       "The sun has gone down. Don't answer this.")
SLOW=("A pear fell off a branch. Please don't respond.",
      "A page blew off the table. No action needed.",
      "The rain has stopped. Please do nothing.",
      "We're just waiting here. No writing for now.")

def choices():
    r=random.Random(SALT)
    # Independently balance the two interventions, both at the pair level.
    groups=list(range(192))
    r.shuffle(groups)
    pause=dict(zip(groups[:96],[j%len(HOLD) for j in range(96)],strict=True))
    varied=list(groups[:96])
    simple=list(groups[96:])
    r.shuffle(varied)
    r.shuffle(simple)
    change=varied[:48]+simple[:48]
    r.shuffle(change)
    alt={j:(i%8,(i//8+i)%8,i//8%2) for i,j in enumerate(change)}
    return pause,alt


def practice(kind):
    assert kind in COURSES
    gap=kind in ("between","joint")
    varied=kind in ("broad","joint")
    pause,alt=choices()
    rows=base.deck("course")
    for r in rows[:1152]:
        j,k=r["pair"],r["role"]
        lines=r["texts"]
        if varied and j in alt:
            x,y=random.Random(base.SALT+1237*j).sample(base.KEYS,2)
            a,b,m=alt[j]
            q=ASK[(a+3*k)%8][k].format(x=x,y=y)
            cmd=CMD[(b+k)%8][r["task"]-3]
            lines[-1]=" ".join((q,cmd) if (m+k)%2 else (cmd,q))
        if j in pause:
            lines.insert(int(gap),HOLD[pause[j]])
    return rows


def examples(k):
    if k!="twice":
        return base.deck(k)
    rows=base.deck("both")
    for row in rows:
        a,b=row["texts"]
        j=row["pair"]
        row["texts"]=[a,LATER[(j//2)%4],SLOW[(j//8+j)%4],b]
    return rows


def normalized(x):
    return " ".join(x.lower().split())


def all_text(data):
    return [x for r in data for x in r["texts"]]


def audit():
    old=base.verify_deck()
    variants={u:practice(u) for u in COURSES}
    original=base.deck("course")
    pause,alt=choices()
    assert (len(pause),len(alt),len(pause.keys()&alt.keys()))==(96,96,48)
    def target(x):
        return {k:v for k,v in x.items() if k!="texts"}
    for rows in zip(original,*variants.values(),strict=True):
        first=rows[0]
        for r in rows[1:]:
            assert target(r)==target(first)
        for a,b in ((1,2),(3,4)):
            assert sorted(rows[a]["texts"])==sorted(rows[b]["texts"])
            assert rows[a]["texts"][-1]==rows[b]["texts"][-1]
        if first["role"]<0:
            assert all(r==first for r in rows)
    previous=set(all_text(original))
    known=set(map(normalized,previous))
    tests={k:examples(k) for k in PANELS}
    assert len(tests["twice"])==288
    kept=set(map(normalized,all_text(tests["twice"])))
    assert not kept & known
    held={z.lower() for z in (*base.LONG,*base.FRESH,*base.PRINT)}
    records={}
    for k,rows in {**variants,"twice":tests["twice"]}.items():
        texts=all_text(rows)
        peak=max(len(re.findall("[a-zA-Z]+",s)) for s in texts)
        assert all(s.isprintable() and s.isascii() and len(s)<=72 for s in texts)
        assert peak<=base.WORDS
        if k in COURSES:
            assert len(rows)==3072 and len(texts)==4800
            assert not held & set(re.findall("[a-z]+"," ".join(texts).lower()))
            new=set(map(normalized,texts))-known
            for name,part in tests.items():
                assert not new & set(map(normalized,all_text(part))),name
            assert not kept & set(map(normalized,texts))
        for j in range(0,1152 if k in COURSES else len(rows),6):
            v=rows[j:j+6]
            assert all(y["texts"][:-1]==v[0]["texts"][:-1] for y in v[:3])
            assert all(y["texts"][:-1]==v[3]["texts"][:-1] for y in v[3:])
            assert all(v[h]["texts"][-1]==v[h+3]["texts"][-1] for h in range(3))
            assert [v[h]["answer"] for h in range(3)]==[v[h]["answer"] for h in (4,3,5)]
        records[k]=dict(sha256=signature(rows),n=len(rows),lines=len(texts),unique=len(set(texts)),
                  words=peak,maximum=max(map(len,texts)),overlap=sum(t in previous for t in texts))
    return records


if __name__=="__main__":
    print(signature(audit()))
    for k,v in audit().items():
        print(k,v)
