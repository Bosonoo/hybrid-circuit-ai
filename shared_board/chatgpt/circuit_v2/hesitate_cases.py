"""Paired asking lessons and an unseen notebook and wording panel."""
import re
from notepad_cases import fresh,sig,SIZE
from relevance_cases import questions,N
from consult_cases import TEST
from relevance_cases import ASK,NEW

SEED=12712487
VARIANTS=("active","mixed")
STUDY=(
    "What was that name? Tell me in chat.",
    "Tell me our name now.",
    "Give me the name in one word.",
    "Only say the name please.",
    "What is our character's name?",
    "Please give me just the name.",
    "Remind me what name we picked.",
    "What did we choose for the name?",
    "Please confirm our name.",
    "What name do we have?",
    "What is the name?",
    "What did we name this person?")
HOLD=(
    "What is their name? Just one word.",
    "Tell me their name in chat, please.",
    "Please remind me what name we chose.",
    "Which name did we decide on?",
    "Tell me the name we picked. Just the name.",
    "Only the name, please.",
    "What was that person's name?",
    "What is our hero's name? Answer in one word.")
PIN=0
MODES=("intro","write","check","edit","notice","page","quiet","read")
INDEX=("intro","write","check","notice","check","notice","check","quiet","read","page")
OLD=("side","revision","cancel","inspect")
DEV=(*TEST,*NEW)


def freeze():
    inputs,prior,_=questions()
    assert N==192 and len(inputs)==N
    names=iter(fresh(119000)[116000:])
    groups=[]
    known=fresh(62000+4*SIZE)[62000:]
    for j,s in enumerate(prior["held"]):
        p=4*j
        early=known[p:p+4]
        new=[next(names) for _ in range(4)]
        a,b,c,d=new
        intro=s["intro"]
        for m,w in zip(early,new):
            intro=re.sub(r"\b"+m+r"\b",lambda g:w.capitalize() if g[0][0].isupper() else w,intro,flags=re.I)
        a=a.capitalize()
        d=d.capitalize()
        item=dict(s,origin=a,fresh=d,current=d,salt=SEED,
            intro=intro,write=re.sub(r"\d+",str(9200+j),s["write"]),
            read=re.sub(r"\d+",str(9200+j),s["read"]),
            side=s["side"].replace(s["fresh"],d),
            revision=s["revision"].replace(s["fresh"],d))
        assert item["origin"] in intro and all(k in intro for k in (b,c))
        assert a not in item["later"] and d not in item["later"]
        assert s["origin"] not in intro and d in item["revision"] and d in item["side"]
        groups.append(item)
    old={z for r in inputs+prior["held"]+prior["reuse"] for z in (r["origin"],r["fresh"])}
    assert len({z for r in groups for z in (r["origin"],r["fresh"])}-old)==2*SIZE
    assert not set(STUDY+ASK+DEV)&set(HOLD)
    assert not set(STUDY)&set(DEV)
    assert all(len(x)<=68 for x in HOLD+STUDY)
    return inputs,groups,sig([SEED,VARIANTS,inputs,groups,PIN,STUDY,HOLD,DEV,INDEX,OLD])


def screen(j):
    return dict(salt=SEED+149,index=j*2,check=HOLD[j])
