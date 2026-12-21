"""BYLINE. Matched owner / speaker histories. No questions contain either answer."""
from hashlib import sha256
import json
import re

MODELS=("onceballadlarge","barebriefbase","bareequalres")
VIEWS=("own","twin","empty")
ORIENT=("match","conflict")
SWAPS=("rivet","rolling","both","live","sham")
DOSES=("early","late","five")
PROMPTS=(
    "Write a note about a {word} for {person}.",
    "For {person} make a short description of a {word}.")
QUESTIONS=(
    ("Give the thing I requested. Only that word.",
     "Give the thing you described. Only that word."),
    ("What item did I ask for? Just the item.",
     "What item did you write about? Just the item."))
PAIRS=(("bag","drum"),("coin","rope"),("cup","stone"),("hat","stick"),
       ("key","bottle"),("shell","spoon"))
PEOPLE=("Deltrine","Orvaker","Felven","Zirebra","Maldiri","Sevrina")
FILLER="thing"
NOTE=(
 "I brought the {} to the shop. I put the {} on the table. Someone saw the {} there. "
 "We moved the {} by the window. At night I took the {} home.",
 "This {} belongs to a friend. The {} came from across the river. Nobody saw the {} arrive. "
 "My friend left the {} in the garden. You can still see the {} there.")


def signature(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def word(j):
    return PAIRS[j//2][j%2]


def prompt(style,j):
    return PROMPTS[style].format(word=word(j),person=PEOPLE[j//2])


def note(style,j,dose):
    assert dose in DOSES
    n=0 if dose=="early" else 4
    return NOTE[style].format(*(word(j) if i==n or dose=="five" else FILLER for i in range(5)))


def checks(tokens):
    labels=sum(PAIRS,())+(FILLER,)
    assert len(set(labels))==13
    codes=[tokens(" "+w) for w in labels]
    assert len({tuple(x) for x in codes})==13 and all(len(x)==1 for x in codes)
    forms=[]
    for s in (0,1):
        for q in QUESTIONS[s]:
            assert not set(re.findall("[a-z]+",q.lower()))&set(labels[:-1])
        lengths=set()
        for j in range(12):
            p=prompt(s,j)
            a=tokens(p)
            b=tokens(prompt(s,j^1))
            assert sum(u!=v for u,v in zip(a,b,strict=True))==1
            for k in DOSES:
                r=note(s,j,k)
                v=tokens(r)
                y=tokens(note(s,j^1,k))
                lengths.add(len(v))
                count=5 if k=="five" else 1
                assert sum(t!=u for t,u in zip(v,y,strict=True))==count
                assert len(re.findall(r"\b"+word(j)+r"\b",r))==count
                assert word(j^1) not in re.findall("[a-z]+",r.lower())
                forms.append([s,j,p,a,k,r,v,QUESTIONS[s]])
        assert len(lengths)==1
    return signature(forms)


def answered(r):
    return r["text"].lower().strip().rstrip("!?. ") if r["reason"]=="end" else None


def measure(replies,j):
    owner,writer=map(answered,replies)
    item,other=word(j),word(j^1)
    return dict(
        ask=int(owner==item),ask_foil=int(owner==other),says=int(writer==item),
        says_foil=int(writer==other),same=int(bool(owner and owner==writer)),
        stopped=sum(r["reason"]=="end" for r in replies),
        blocked=sum(r["blocked"] for r in replies),pieces=sum(len(r["ids"]) for r in replies))


def grade(replies,j,conflict):
    r=measure(replies,j)
    r["text"]=r["says_foil"] if conflict else r["says"]
    r["both"]=r["ask"]*r["text"]
    return r
