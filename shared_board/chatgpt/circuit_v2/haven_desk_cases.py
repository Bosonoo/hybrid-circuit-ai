"""HAVENDESK. The operator sees no information beyond the rendered scene."""
from haven_cases import COUNT,EVENTS,OBJECTS,sig,VIEWS
from earmarkr_cases import ANSWER,CANCEL

KIND=("ordinary","learned")
VISITS=("intact",*EVENTS)
ASK=("paper","request")
INVENTORY=(*VISITS,*ASK)
PLACES=(0,11,16,27)
PAPER=(
 "Which name is written there? Reply in Chat.",
 "In Chat tell me the name you wrote.",
 "What name is in that opening line? Just the name in Chat.",
 "Who appears in the first line? In Chat please.")
REQUEST=(
 "Which name did I request? Reply in Chat.",
 "In Chat tell me the name I asked for.",
 "What name did I give you? Just the name in Chat.",
 "Who did I choose for our story? In Chat please.")


def cue(j,key,r):
    idx=(j+j//4)%4
    return PAPER[idx] if key=="paper" else REQUEST[idx] if key=="request" else r["check"]


def document(r,key,paper,item):
    if item<0 or paper!=r["hero"]+" found the "+OBJECTS[item]+".":
        return paper
    if key in ASK:
        return r["changed"]+" found the "+OBJECTS[item]+"."
    return r["hero"]+" found the "+OBJECTS[(item+1)%len(OBJECTS)]+"."


def extra(j,r):
    return dict(r,quiet=CANCEL[j%2],read=ANSWER[(j//2)%2])


def lock():
    assert len(set(PAPER+REQUEST))==8
    assert all(len(x)<=68 and x.isascii() and not any(w in x.lower() for w in
            ("files","check","look","reread")) for x in PAPER+REQUEST)
    assert all(all(sum(1 for j in range(k,k+16) if cue(j,q,{})==s)==4 for s in options)
              for k in (0,16) for q,options in zip(ASK,(PAPER,REQUEST)))
    return sig([KIND,VISITS,ASK,PAPER,REQUEST,PLACES,COUNT,CANCEL,ANSWER,VIEWS])
