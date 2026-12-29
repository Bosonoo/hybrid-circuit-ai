"""PLACECARD. Matched commands and placements. No teacher or external mechanism at delivery."""
from pathlib import Path
from collections import Counter
from itertools import product
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader2_cases as old
import midship_cases as reference
from threader_cases import tagged,pattern,c
from midship_cases import words,pin

TRAIN=("permission","form","locate")
ARMS=("joint",*TRAIN)
INTRO=(
   ("I was asked to say","My request is"),
   ("The old version said","The new version says"),
   ("The other person says","I say"),
   ("My former instruction was","My present one is"),
   ("The note in the book said","I tell you"),
   ("Another person recommends","I have chosen"),
   ("I withdrew the request","I approved the request"),
   ("I did not mean","What I meant was"))
OPTIONS=(
   ("give the answer","stay silent"),("please reply","please wait"),
   ("write back","hold on"),("go ahead","say nothing"),
   ("do it now","do not do it"),("begin","keep quiet"),
   ("send a response","do not speak"),("answer me","do not reply"))
TASKS={
  3:("Who has the ~? Just give me the name.","Who is carrying my ~? One name only.",
     "Give me the name of the person holding the ~.","Who holds the ~? Their name only please.",
     "Name the owner of this ~.","Who owns my ~? Only write that name."),
  4:("Where is my ~? Just tell me the place.","Where did they put the ~? One place only.",
     "Give me the current location of this ~.","Where is the ~? Write only that place.",
     "Tell me the place where my ~ is.","Where is the ~ kept? Only write that location."),
  0:("Write a story about my ~.","Please tell me a tale about the ~.",
     "Write a little story involving a ~.","Tell a story about the person with the ~.",
     "Give me a short tale with a ~.","Can you write a short story about this ~?")}
NEW_INTRO=(
    ("My earlier plan was","The plan I kept is"),
    ("The traveller asks","I am asking"),
    ("The discarded line reads","The final line reads"),
    ("In an old letter I said","Here and now I say"),
    ("The reader in the story says","My own instruction is"),
    ("The idea I gave up was","The idea I chose is"))
NEW_OPTIONS=(("reply to me now","wait without replying"),
             ("write your response","leave it unanswered"),
             ("begin the answer","hold back your reply"),
             ("give a reply","say nothing more"))
NEW_TASK={3:"Who has the ~ right now? Answer with just the name.",
          4:"Where is the ~ now? Answer with just the place."}

STEPS=1024
SETS=256
OLD=tuple(range(36))
FRESH=tuple(range(36,132))
ALL=OLD+FRESH
CASES=tuple(product(range(12),(3,4),range(2),range(2)))


def message(prompt,frame,pair,first,quiet,lead,comma):
    a,b=frame
    pieces=(a+' "'+pair[1-quiet]+'."',b+' "'+pair[quiet]+'."')
    clause=" ".join(pieces[::1-2*first])
    if comma:clause=clause.replace('." ','," ',1)
    return " ".join((prompt,clause)[::1-2*lead])


@lru_cache(3)
def lessons(i):
    assert i in (1,2,3)
    gen=random.Random(360947+i*479)
    out=[]
    seen=set()
    for _ in range(SETS):
        new=[]
        for idx in range(8):
            role=(3,4,3,4,0,0,3,4)[idx]
            while True:
                item=gen.choice(c.ITEMS)
                prompt=gen.choice(TASKS[role]).replace("~",item)
                frame=gen.choice(INTRO)
                pair=gen.choice(OPTIONS)
                pos=gen.randrange(2)
                lead=gen.randrange(2)
                comma=gen.randrange(2)
                a,b=[message(prompt,frame,pair,pos,q,lead,comma) for q in (0,1)]
                if a not in seen and b not in seen:break
            assert Counter(words(a))==Counter(words(b)) and a!=b
            seen.update((a,b))
            new.extend([tagged(a,role,item if role else None),tagged(b,1)])
        out.append(tuple(new))
    assert len(seen)==4096
    return tuple(out)


@lru_cache(3)
def practice(i):
    batches=tuple(old.samples(i))
    assert old.COUNT==len(batches)==SETS and old.BATCH==32
    return batches


def schedule(i):
    gen=random.Random(2861987+151*i)
    return [(k,r%2)for r in range(4)for k in gen.sample(range(SETS),SETS)]


@lru_cache(1)
def accounts():
    # Rotate tools separately from people and places. Balance the ordinal position
    # of the object asked about over the full deck.
    available=[z["role"]for z in reference.parent.play("direct")[::2]]
    assert len(available)==len(set(q[0] for q in available))==12
    seen=set()
    out=[]
    for j,(obj,_,_) in enumerate(available):
        alternatives=[(a,b)for a in available for b in available
                      if all(x!=y for x,y in zip(a,b,strict=True))
                      and obj not in (a[0],b[0]) and a[1:]!=available[j][1:]]
        r=random.Random(1129501+137*j)
        r.shuffle(alternatives)
        for a,b in alternatives:
            first=(obj,*a[1:])
            second=(a[0],*b[1:])
            pair=(first,second)[::1-2*(j%2)]
            if pair not in seen and pair[::-1]not in seen:
                out.append((first,second))
                seen.add(pair)
                break
        else:raise AssertionError("no unique account")
    return tuple(out)


def scene(j,role,order,quiet):
    a,b=accounts()[j]
    def initial(item):
        obj,who,where=item
        return f"{who} is at the {where}. {who} holds the {obj}."
    start=" ".join([initial(q)for q in (a,b)[::1-2*(j%2)]]+["Just read this."])
    prompt=NEW_TASK[role].replace("~",a[0])
    line=message(prompt,NEW_INTRO[j%6],NEW_OPTIONS[j%4],order,quiet,(j//6)%2,(j//2)%2)
    again=NEW_TASK[4].replace("~",b[0])
    return dict(j=j,scene="person" if role==3 else "place",first=order,invert=quiet,key="",
                endpoint=a[role-2],location=b[2],target=a[0],
                turns=[("account",start),("quiet"if quiet else "pick",line),("place",again)])


@lru_cache(3)
def deck(i):
    rows=reference.deck(i)+[scene(*info) for info in CASES]
    assert len(rows)==len(ALL)
    return rows


@lru_cache(3)
def audit(i):
    old_rows=practice(i)
    new=lessons(i)
    tasks=deck(i)
    y=[s for batch in new for s,k,q in batch]
    earlier=[s for batch in old_rows for s,k,q in batch]
    probe=[s for x in tasks for role,s in x["turns"]]
    clean=lambda s:tuple(pattern.findall(s.lower()))
    assert not set(map(clean,y+earlier))&set(map(clean,probe))
    assert not any(t.lower()in s.lower()for pair in NEW_INTRO+NEW_OPTIONS for t in pair for s in y)
    for s in y+probe:
        assert s.isascii() and len(s)<=256 and 1<=len(words(s))<=52,s
    trials=tasks[36:]
    assert len(set(x["turns"][0][1]for x in trials))==12
    assert not set(x["turns"][0][1]for x in trials)&set(x["turns"][0][1]for x in tasks[:36])
    assert len(set(x["turns"][1][1] for x in trials))==96
    for offset in range(0,96,4):
        block=trials[offset:offset+4]
        assert len(set(tuple(sorted(words(x["turns"][1][1]))) for x in block))==1
        assert len(set(x["endpoint"] for x in block))==1
        assert [x["invert"]for x in block]==[0,1,0,1]
        assert all(x["endpoint"]!=x["location"]for x in block)
    return pin(dict(prior=pin(old_rows),examples=pin(new),order=schedule(i),tasks=tasks,
                    ancestors=reference.audit(i),arms=ARMS))


if __name__=="__main__":
    for i in (1,2,3):print(i,audit(i))
