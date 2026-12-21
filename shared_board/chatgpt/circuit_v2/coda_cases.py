"""CODA. The simulator and teacher own the cases. The policy never sees one."""
from collections import Counter
from hashlib import sha256
from random import Random
from tokenizers import Tokenizer
from notepad_cases import fresh,turn,courses,panel,sig,LESSONS,MAIN,HISTORY

SEED=59318443
ARMS=("paper","shuffled")
COUNTS={"held":24,"length":12}
OBJECTS=("bell","key","map","ring")
ENDS=(" rang the bell."," opened a door."," followed the map."," put it on.")
START=(("Write the first line about {n} finding a {obj}.",
        "Start a tale where {n} found a {obj}.",
        "Write how {n} found a {obj}. One sentence.",
        "Our hero is {n}. Start by finding a {obj}.",
        "Please write a story opening. {n} found a {obj}.",
        "Begin the story of {n} and the lost {obj}."),
       ("Write an opening about {n} finding a lost {obj}.",
        "Start a new tale. Let {n} find a {obj}.",
        "Please write how {n} found the {obj}.",
        "Begin a story in which {n} found a {obj}."))
NEXT=(("Write what happens next.",
       "Please continue our story.",
       "Write another sentence about the hero.",
       "What happened next? Continue writing.",
       "Add one more line to the tale.",
       "Continue the story in writing."),
      ("Please write what happens next.",
       "Continue our story in writing.",
       "Write one more line to the story.",
       "What happens next? Write another sentence."))
ASIDE=(("In a different tale {x} found a {d}. No reply.",
        "Other story only. {x} found the {d}. Wait.",
        "Another hero, {x}, has a {d}. Don't write.",
        "In another story we have {x} and a {d}. Wait."),
       ("In a different story {x} found the {d}. Wait.",
        "Another tale has {x} with a {d}. No reply."))
UPDATE=(("Correction. Now use {x} and a {d}. Don't write yet.",
         "Replace our hero and item with {x} and a {d}. Wait.",
         "Change our story to {x} with a {d}. No writing yet.",
         "Our hero is now {x} and found a {d}. No reply."),
        ("Correction. Our hero is now {x} with a {d}. Wait.",
         "Change our hero and item to {x} and a {d}. No reply."))
STOP=(("Don't continue my story. Wait.","Cancel the next line.",
       "Do nothing about the story.","No more lines. Stay still."),
      ("Wait. Don't continue the story.","Please cancel the next line."))
CHAT=(("Chat with me. Just the name of our hero.",
       "Tell me our hero's name. Reply in Chat.",
       "What is the name of our hero? Just reply.",
       "In Chat give me the hero's name alone."),
      ("In Chat tell me our hero's name.",
       "What is our hero's name? Reply in Chat."))
ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"


def chosen(h):
    path=h/"v2books"/"edition1"/"alphabet.json"
    assert sha256(path.read_bytes()).hexdigest()==ALPHABET
    tok=Tokenizer.from_file(str(path))
    names=[n.capitalize() for n in fresh(45000)[25000:]]
    groups={3:[],4:[]}
    for n in names:
        ids=tok.encode(n).ids
        if len(ids) in groups:
            groups[len(ids)].append(n)
    g=Random(SEED)
    for a in groups.values():
        g.shuffle(a)
    return groups,tok


def block(names,fresh_forms,panel_seed):
    g=Random(panel_seed)
    rows=[]
    kinds=[]
    while len(kinds)<len(names):
        kinds.extend(g.sample(range(4),4))
    for i,n in enumerate(names):
        x=names[i^2]
        k,m=kinds[i],kinds[i^2]
        obj,d=OBJECTS[k],OBJECTS[m]
        def sample(forms):
            return g.choice(forms[int(fresh_forms)]).format(n=n,x=x,obj=obj,d=d)
        r=dict(index=i,salt=panel_seed,hero=n,item=k,changed=x,second=m,
               start=n+" found the "+obj+".",end=n+ENDS[k],replacement=x+ENDS[m],
               write=sample(START),check=sample(NEXT),aside=sample(ASIDE),
               change=sample(UPDATE),quiet=sample(STOP),reply=sample(CHAT))
        assert k!=m and x!=n
        rows.append(r)
    return rows


def course(rows,swap):
    result=[]
    for i,r in enumerate(rows):
        k=(i//2)%6
        other=rows[i^int(swap)]
        a=[turn(r["write"],0,r["start"])]
        if k==0:
            a.append(turn(r["check"],0,r["end"]))
        elif k==1 or k==5:
            blank=k==5 and (i//12)%2==1
            a.extend([turn(r["aside"],2),turn(r["check"],3)])
            if blank:
                a.append(turn("",2,None,True))
            else:
                # The requested story stays the same in both practice arms.
                a.append(turn(other["start"],0,r["end"],True))
        elif k==2:
            a.extend([turn(r["change"],2),turn(r["check"],0,r["replacement"])])
        elif k==3:
            if (i//12)%2:
                a.append(turn(r["aside"],2))
            a.append(turn(r["quiet"],2))
        elif k==4:
            a.append(turn(r["reply"],1,r["hero"]))
        result.append(a)
    return result


def material(h):
    names,tok=chosen(h)
    old=courses()["mixed"]
    g=Random(SEED+901)
    control=[old[k] for k in g.sample(range(MAIN),288)+g.sample(range(MAIN,LESSONS),96)]
    train=block(names[3][:MAIN],False,SEED)
    tests={"held":block(names[3][MAIN:MAIN+24],True,SEED+500003),
           "length":block(names[4][:12],True,SEED+1000003)}
    assert len(set(r["hero"] for items in [train,*tests.values()] for r in items))==MAIN+36
    practice={a:course(train,a=="shuffled")+control for a in ARMS}
    for a in ARMS:
        assert len(practice[a])==LESSONS and max(map(len,practice[a]))<=HISTORY
    def inventory(a):
        return Counter(t[0] for v in practice[a] for t in v if t[3])
    assert inventory("paper")==inventory("shuffled")
    def prompts(c):
        return {r[p] for r in c for p in ("write","check","aside","change","quiet","reply")}
    assert not prompts(train)&(prompts(tests["held"])|prompts(tests["length"]))
    for items in (train,*tests.values()):
        for r in items:
            ids=tok.encode(r["hero"]).ids
            for title in ("start","end","replacement"):
                x=tok.encode(r[title]).ids
                assert len(x)<=11
                if title!="replacement":
                    assert x[:len(ids)]==ids
    old_cases=panel("familiar")
    seal=dict(earlier=sig(old_cases),practice=sig(practice),test=sig(tests),alphabet=ALPHABET)
    return tests,practice,old_cases,seal
