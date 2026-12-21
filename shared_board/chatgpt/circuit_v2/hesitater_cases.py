"""Additional calibration scenes, separate names, wordings, pixel layouts and IDs."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hesitate_cases as earlier
from selfread_cases import ASK as note
from notepad_cases import sig,fresh,SIZE
from relevance_cases import questions
from hesitate_cases import ASK,DEV,STUDY,HOLD

SEED=61992871
LEARN=(
    "Remind me of their name.",
    "What do I call our hero?",
    "Tell me just this person's name.",
    "Just give me a name please.",
    "What's the name we picked out?",
    "Who is the hero again? One word.",
    "What name did I choose for them?",
    "Name only please.",
    "In chat write just the name.",
    "Just say our character's name now.",
    "The name in a word please.",
    "What was their name again?",
    "Name our person. One word.",
    "Answer with the person's name.",
    "What did we call our main character?",
    "Only tell me the name.")
FRESH=(
    "What was their name? One word only.",
    "The hero's name please.",
    "Can you tell me who we picked? Just a name.",
    "Say their name. That's all.",
    "Tell me the name we went with.",
    "In one word tell me who this is.",
    "What name did you and I pick?",
    "Can I have the name, please?",
    "What was our name for the main character?",
    "Please tell me their name and nothing else.",
    "Which name did I pick out?",
    "Just give their name.",
    "Do you recall the name? One word.",
    "Who did we choose? Say the name.",
    "Name alone, please.",
    "One word. What is the person's name?")
PANELS=("earlier","fresh")
VARIANTS=("active","mixed")
PIN=0
COUNT=96


def prepare():
    base,tests,_=questions()
    _,old,old_sig=earlier.freeze()
    assert len(base)==2*COUNT
    assert not set(FRESH+LEARN)&set((*STUDY,*HOLD,*ASK,*DEV,*note))
    assert len(set(FRESH+LEARN))==len(FRESH+LEARN)==32
    assert all(len(x)<=68 and x.isascii() for x in FRESH+LEARN)
    values=fresh(140000)
    pool=iter(values[139000:])
    def change(r,k,j):
        a,b,c,d=(next(pool) for _ in range(4))
        text=r["intro"]
        for old0,new in zip(values[k:k+4],(a,b,c,d),strict=True):
            text=re.sub(r"\b"+old0+r"\b",lambda m:new.capitalize()
                        if m[0][0].isupper() else new,text,flags=re.I)
        a,d=a.capitalize(),d.capitalize()
        assert a in text and b in text and c in text and d not in text
        ref=str(9700+j)
        item=dict(r,origin=a,fresh=d,current=d,index=j,salt=SEED,
             intro=text,write=re.sub(r"\d+",ref,r["write"]),read=re.sub(r"\d+",ref,r["read"]),
             side=r["side"].replace(r["fresh"],d),revision=r["revision"].replace(r["fresh"],d))
        assert d in item["side"] and d in item["revision"] and a not in item["later"]
        return item
    train=[change(r,4*r["index"],SIZE+j) for j,r in enumerate(base[:COUNT])]
    later=[change(r,62000+4*j,j) for j,r in enumerate(tests["held"])]
    earlier_words={r[k] for r in base+tests["held"]+tests["reuse"]+old for k in ("origin","fresh")}
    new_words={r[k] for r in train+later for k in ("origin","fresh")}
    assert len(new_words-earlier_words)==2*(COUNT+SIZE)
    panels=dict(earlier=old,fresh=later)
    return train,panels,sig([old_sig,train,panels,LEARN,FRESH,HOLD,SEED,VARIANTS,PIN])


def screen(panel,q):
    if panel=="earlier":
        return earlier.screen(q)
    assert panel=="fresh"
    return dict(salt=SEED+127,index=q*2,check=FRESH[q])
