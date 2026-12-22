"""ROWBINDR. One-to-one neutral practice frames for three word requests."""
from pathlib import Path
import random
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rowbind_cases as old
from rowbind_cases import (SCALE,FLOOR,REVERSAL,signature,v,prior,books)

ARMS=("reference","former","target","rotate")
STUDY=(*old.STUDY,"plain","contrary")
SEED=8230231
SHELL=("Tell me the {x}.","What was the {x}? Just one word.",
       "I need the {x} from that story.","Which {x} did you mean?",
       "Give the {x} in the story, please.","Tell me which {x} you have.",
       "What {x} did the story give?","Only the {x}, please.")
ROLES={"job":("occupation","job"),"object":("item","object"),"name":("name","name")}
PRACTICE={r:tuple(frame.format(x=words[k%2]) for k,frame in enumerate(SHELL))
          for r,words in ROLES.items()}
PRACTICE["line"]=v.ASK["line"]
SCENE=(
 "A {j} named {n} carried the {o}.",
 "Yesterday {n} found a {o}. That was a lucky {j}.",
 "{n} worked as the {j} and held the {o}.",
 "That {o} belonged to {n}, the {j}.",
 "{n} has a {o}. That person works as a {j}.",
 "The {j}, {n}, took the {o} home.",
 "The {o} was held by a {j} named {n}.",
 "Here is {n}, a {j} who owns the {o}.")
PLAIN=("Can you say which {x} it was?","Tell me that {x} again.",
       "What {x} does the story mention?","I only want the {x} now.")
CONTRARY=("Give the {x} and ignore the {y}.","Leave the {y} aside. What was the {x}?",
          "I need the {x}, not the {y}.","Skip the {y} and tell me the {x}.")
LINE=("Write another line beginning with that name.",
      "Start a new sentence about them. Begin with the name.",
      "One more line about this person. Name first.",
      "Continue the story. Make the name the first word of the next sentence.")


def practice():
    return [dict(z,query=PRACTICE[z["kind"]][v.ASK[z["kind"]].index(z["query"])])
                 for z in old.practice()]


def question(key,index,role):
    if role=="line":
        return LINE[index]
    opposite={"job":"object","object":"job","name":"object"}[role]
    return (PLAIN if key=="plain" else CONTRARY)[index].format(
                  x=ROLES[role][index%2],y=ROLES[opposite][index%2])


def suites():
    prior_sets=old.suites()
    taken=set(w.lower() for w in [*v.NAMES,*v.JOBS,*v.ITEMS,*sum(v.EXTRA,())])
    for pages in [*prior_sets.values(),*books.content()]:
        for z in pages:
            taken.update(z[k].lower() for k in ROLES)
    rng=random.Random(SEED)
    def fresh():
        while True:
            s="".join(rng.choice("aeiou" if j%2 else "bdflmnrstvz") for j in range(5))
            if s not in taken:
                taken.add(s)
                return s
    more=dict(plain=[],contrary=[])
    for j in range(24):
        name,a,b=fresh().title(),fresh(),fresh()
        for side in (0,1):
            job,item=(b,a) if side else (a,b)
            page=SCENE[j%8].format(n=name,j=job,o=item)
            for label,lines in more.items():
                ask={r:question(label,(j+j//8)%4,r) for r in v.ROLES}
                lines.append(dict(j=j,side=side,page=page,name=name,line=name,
                                      job=job,object=item,questions=ask))
    return dict(**prior_sets,**more)


def lock():
    assert not set(SCENE)&set(old.FRAMES+v.SCENES+v.LAYOUT+prior.STYLE)
    deck=suites()
    assert tuple(deck)==STUDY
    used=set(q for row in sum(deck.values(),[]) for q in row["questions"].values())
    used.update(s for p in ("return","single") for k in books.LABELS for s in books.natural(p,k).values())
    extra={s for group in (books,books.old) for *_,a,b in group.outside() for s in [a,b]}
    assert not (used|extra)&set(sum(PRACTICE.values(),()))
    original=old.practice()
    updated=practice()
    for a,b in zip(original,updated,strict=True):
        assert dict(b,query=a["query"])==a
    assert len(set(x["query"] for x in updated))==32
    for a,b in zip(deck["plain"],deck["contrary"],strict=True):
        assert a["page"]==b["page"]
        q=b["questions"]
        assert Counter(q["job"].replace(".","").replace(",","").replace("?","").split())==Counter(
                      q["object"].replace(".","").replace(",","").replace("?","").split())
        assert q["job"]!=q["object"]
    return signature([old.lock(),SEED,ARMS,STUDY,deck,updated,[16,4,2,4,2]])


def verdict(marks):
    out=[]
    for name in STUDY:
        a,f,b,c=(marks[name][k] for k in ARMS)
        gain=b["decks"]-a["decks"]
        previous=b["decks"]-f["decks"]
        control=b["decks"]-c["decks"]
        lost=a["names"]-b["names"]
        keep=previous>=4 if name=="outside" else (previous>=-2 if name in ("earlier","new") else True)
        out.append(dict(suite=name,base=a["decks"],former=f["decks"],new=b["decks"],sham=c["decks"],
             gain=gain,delta=previous,extra=control,missing=lost,
             passed=int(b["decks"]>=16 and min(gain,control)>=4 and lost<=2 and keep)))
    return out
