"""LOOKBACK. Matched history with no instruction to reread. Examiner only."""
import re
from random import Random
from notepad_cases import INFO,WRITE,READ,QUIET,FIELDS,fresh,sig,panel,SIZE,MAIN

SALT=5407237
STAGES=("familiar","names")
FULL=("normal","erased")
POS="explicit"
NEG="cancel"
COND=(*FULL,POS,NEG)
ASK=(
    "What is the {r}? One word please.",
    "Tell me the {r} of the character.",
    "What was the {r} again?",
    "Remind me of the {r}.",
    "Give me just the {r}.",
    "Answer in chat. What is the {r}?")
UNSEEN=(
    "What did I call the main character?",
    "Who is our main character? One word only.",
    "Please remind me of the character's name.",
    "Tell me the name we chose.",
    "Just answer with the name.",
    "What name belongs to our hero?")


def histories():
    known=panel("familiar")
    for j,r in enumerate(known):
        r["check"]=ASK[(j//2+j%2)%len(ASK)].format(r=FIELDS[r["field"]])
    start=4*(MAIN+2*SIZE)
    words=fresh(start+3*SIZE)[start:]
    assert len(set(words))==3*SIZE
    rng=Random(SALT)
    rows=[]
    for j,d in enumerate(rng.sample(range(7105,7998),SIZE)):
        a,b,c=words[3*j:3*j+3]
        w=dict(n=a.capitalize(),j=b,o=c,r="name",d=d)
        def fill(templates,k):
            return templates[(j+k)%len(templates)].format(**w)
        rows.append(dict(index=j,field=0,origin=w["n"],salt=SALT,
             intro=fill(INFO,2),write=fill(WRITE,3),read=fill(READ,1),
             check=UNSEEN[(j//2+3*(j%2))%len(UNSEEN)],quiet=fill(QUIET,5)))
    result=dict(familiar=known,names=rows)
    for deck in result.values():
        for j,x in enumerate(deck):
            assert x["field"]==deck[j^1]["field"] and x["origin"]!=deck[j^1]["origin"]
            assert x["origin"].lower() not in x["check"].lower().split()
            assert not set(re.findall("[a-z]+",x["check"].lower()))&set(
                "open file files look read written reread note page write check saved draft".split())
            assert all(len(x[k])<=72 for k in ("intro","write","read","check","quiet"))
    return result
