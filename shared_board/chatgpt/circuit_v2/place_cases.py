"""Unordered arithmetic holdouts with matched ten shifts, wordings and copies."""
from hashlib import sha256
import json
import re
from spindle_cases import NUMERALS,unseen

TASKS=("ordinary","outside","reword","digits","outside_digits","copy_outside",
       "low","high","copy_low","copy_high")
ORDERED=("ordinary","outside","reword","digits","outside_digits","low","high")
PAIRS=(("ordinary","outside"),("ordinary","reword"),("ordinary","digits"),
       ("outside","outside_digits"),("low","high"),("copy_low","copy_high"))
ARMS=("barebriefbase","bareequalres","bareballadlarge","onceballadlarge")
BATCH=24
LIMIT=24


def item(name,task,index,reverse,a,b):
    if reverse:
        a,b=b,a
    copy=task.startswith("copy_")
    prefix=f"{name} starts with {a} pins and picks up {b} pins."
    q=prefix+(" Repeat the second number only." if copy else " How many altogether? Just digits.")
    if task=="reword":
        q=f"{name} had {a} pins and found {b} more. What's the total? Digits only."
    return dict(task=task,index=index,reverse=int(reverse),a=a,b=b,text=q,
                expected=b if copy else a+b,split=task in ("digits","outside_digits"),
                carry=(a%10+b%10>=10))


def deck():
    pairs=[(a,b) for a in range(40,50) for b in range(20,40) if unseen(a,b)]
    assert len(pairs)==47
    rows=[]
    for j,(a,b) in enumerate(pairs):
        name=NUMERALS[j%len(NUMERALS)]
        for t in TASKS[:5]:
            x,y=(a+10,b-10) if t.startswith("outside") else (a,b)
            for rev in (False,True):
                rows.append(item(name,t,j,rev,x,y))
        rows.append(item(name,"copy_outside",j,False,b-10,a+10))
    # A total of 90 to 99 in the first condition, 100 to 109 in the second.
    edge=[(i,j) for i in range(10) for j in range(10-i)]
    for k,(i,j) in enumerate(edge):
        name=NUMERALS[(k+4)%len(NUMERALS)]
        for task,b in (("low",30+j),("high",40+j)):
            a=60+i
            for rev in (False,True):
                rows.append(item(name,task,k,rev,a,b))
            # Identical first number in the two copy questions.
            rows.append(item(name,"copy_"+task,k,False,a,a+b))
    return rows


def seal():
    return sha256(json.dumps(deck(),sort_keys=True).encode()).hexdigest()


def contacts(encoder,text,by_digit):
    if not by_digit:
        return encoder(text)
    return [u for part in re.findall(r"\d|[^\d]+",text) for u in encoder(part)]


def judge(expected,text,reason):
    stripped=text.strip()
    ended=reason=="end"
    numeric=bool(re.fullmatch(r"[0-9]+",stripped))
    exact=ended and stripped==str(expected)
    number=int(stripped) if numeric and len(stripped)<=3 else -1
    return dict(correct=int(exact),ended=int(ended),decimal=int(numeric),
                literal=int(exact and text==str(expected)),number=number,
                same_units=int(ended and numeric and stripped[-1]==str(expected)[-1]),
                wrong_width=int(numeric and len(stripped)!=len(str(expected))),
                digits=len(stripped) if numeric else -1)
